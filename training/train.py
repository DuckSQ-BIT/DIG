import os
import os.path as osp
import torch
import torch.distributed as dist
from dataclasses import dataclass, field
from typing import Optional, List
import pathlib
import transformers as tf
from training.dataset import (
    Emu3SFTDatasetCoarseResample,
    IMAGE_MIN_PIXELS,
    ACTION_DOWNSAMPLE_FACTOR,
)
import sys
import wandb
import logging as _logging

from emu3.mllm import Emu3Config, Emu3Tokenizer, Emu3ForCausalLM, Emu3MoE, Emu3MoEConfig
from transformers import AutoModel, Trainer, TrainerCallback
from torch.utils.data import WeightedRandomSampler, DataLoader

# ---------------------------------------------------------------------------
# Patch muon_update to run in eager mode (skip torch.compile / inductor).
#
# Root cause: DeepSpeed decorates muon_update with @compiler.compile()
# (= @torch.compile). During the first backward pass, torch.compile tries to
# generate a Triton kernel for the line:
#   update *= max(1, grad.size(-2) / grad.size(-1))**0.5
# For square weight matrices (e.g. [4096, 4096]), inductor cannot simplify
# the symbolic ratio ks0/ks0 and emits `(ks0/ks0)**0.5`, which Triton rejects:
#   AttributeError: 'tensor' object has no attribute '__pow__'
# This is a PyTorch inductor/Triton limitation with symbolic exponentiation,
# NOT a DeepSpeed logic error.
#
# Fix: wrap muon_update with torch.compiler.disable so it always runs in
# Python-level eager mode. Patched in both the definition module (original_muon)
# and the importing module (stage_1_and_2, which binds a local name at import).
# Performance impact is negligible (5 Newton-Schulz iterations vs full LLM backward).
# ---------------------------------------------------------------------------
try:
    from deepspeed.runtime.zero.muon import original_muon as _muon_orig
    import deepspeed.runtime.zero.stage_1_and_2 as _zero12

    _muon_eager = torch.compiler.disable(_muon_orig.muon_update)
    _muon_orig.muon_update = _muon_eager    # patch definition module
    _zero12.muon_update = _muon_eager       # patch stage_1_and_2 local binding
    _logging.info(
        "[MuonPatch] Wrapped muon_update with torch.compiler.disable — "
        "runs eager to avoid inductor Triton (ks0/ks0)**0.5 codegen failure."
    )
except ImportError:
    # The pinned DeepSpeed version uses AdamW and does not include Muon.
    _muon_orig = None
except Exception as exc:
    _muon_orig = None
    _logging.warning("Optional Muon patch unavailable: %s", exc)


def _patch_muon_optimizer_defaults(optimizer):
    """
    MuonWithAuxAdam passes dict() as defaults (original_muon.py:219).
    HF cosine_with_min_lr scheduler needs optimizer.defaults['lr'] to compute
    min_lr_rate = min_lr / defaults['lr']. Inject the Adam group lr as base lr.
    Only patches when 'lr' is genuinely absent (no-op for standard AdamW).
    No-op for DummyOptim (HF placeholder before DS takes over — has no param_groups).
    """
    if optimizer is None:
        return
    if not hasattr(optimizer, 'param_groups'):
        # DummyOptim or other placeholder — skip silently
        return
    if 'lr' not in getattr(optimizer, 'defaults', {}):
        adam_groups = [g for g in optimizer.param_groups if not g.get('use_muon', False)]
        if adam_groups:
            optimizer.defaults['lr'] = adam_groups[0]['lr']
            _logging.warning(
                f"[MuonScheduler] optimizer.defaults missing 'lr' (MuonWithAuxAdam uses "
                f"empty defaults). Injecting lr={optimizer.defaults['lr']} from Adam "
                f"param group so cosine_with_min_lr can compute min_lr_rate."
            )


class WeightedSamplerTrainer(Trainer):
    def create_scheduler(self, num_training_steps, optimizer=None):
        _patch_muon_optimizer_defaults(optimizer if optimizer is not None else self.optimizer)
        return super().create_scheduler(num_training_steps, optimizer=optimizer)

    def get_train_dataloader(self):
        sample_weights = torch.tensor(
            self.train_dataset.sample_weights, dtype=torch.double
        )

        # Each rank samples from the FULL dataset using the same weights,
        # but with a different random seed to ensure data diversity across ranks.
        # This preserves the dataset rebalancing effect of WeightedRandomSampler
        # while ensuring different ranks see different samples.
        if dist.is_initialized():
            rank = dist.get_rank()
        else:
            rank = 0

        generator = torch.Generator()
        generator.manual_seed(42 + rank)

        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True,
            generator=generator
        )

        return DataLoader(
            self.train_dataset,
            batch_size=self._train_batch_size,
            sampler=sampler,
            collate_fn=self.data_collator,
            drop_last=self.args.dataloader_drop_last,
            num_workers=self.args.dataloader_num_workers,
            pin_memory=self.args.dataloader_pin_memory,
            persistent_workers=(
                self.args.dataloader_num_workers > 0
                and getattr(self.args, "dataloader_persistent_workers", True)
            ),
        )

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        inputs.pop('static_keep_ratio', None)
        inputs.pop('task_video_drop_ratio', None)
        return super().compute_loss(model, inputs, return_outputs, **kwargs)


import json as _json

def _log_high_loss_sample(step, episode_path, horizon_frame_paths, loss, gt, pred, log_dir):
    """Append one JSONL entry for a high-loss sample and emit a WARNING.

    Output file: {log_dir}/high_action_loss_samples.jsonl
    Each line:
        {
          "step": int, "loss": float,
          "episode_path": str, "horizon_frame_paths": list[str],
          "gt":   list[list[float]],   # shape [T_a, action_dim]
          "pred": list[list[float]],   # shape [T_a, action_dim]
        }

    For MP4 episodes the original frame index is encoded in each horizon path:
        "video:///path/ep.mp4::ORIG_IDX"
    """
    entry = {
        "step": step,
        "loss": round(loss, 6),
        "episode_path": episode_path,
        "horizon_frame_paths": horizon_frame_paths,
        "gt":   gt,    # nested list [T_a][action_dim]
        "pred": pred,  # nested list [T_a][action_dim]
    }
    _logging.warning(
        f"[HighActionLoss] step={step} loss={loss:.4f} ep={episode_path} "
        f"horizon={horizon_frame_paths}"
    )
    log_file = os.path.join(log_dir, "high_action_loss_samples.jsonl")
    with open(log_file, "a") as f:
        f.write(_json.dumps(entry) + "\n")


def _trace_high_loss_samples(model, episode_paths, horizon_frame_paths, global_step, args):
    """Check model._last_per_sample_action_loss and log samples above threshold.

    Only runs on rank 0 (each GPU sees its own sub-batch; rank 0 logs its own).
    No-op when episode_paths / horizon_frame_paths were not forwarded by collator
    or when _last_per_sample_action_loss is absent (non-xpred experts).
    """
    threshold = args.high_action_loss_threshold
    if threshold < 0:
        return
    is_rank0 = not dist.is_initialized() or dist.get_rank() == 0
    if not is_rank0 or episode_paths is None or horizon_frame_paths is None:
        return
    # Unwrap DDP / DeepSpeed to access the plain Emu3MoE attributes.
    bare_model = getattr(model, 'module', model)
    per_sample = getattr(bare_model, '_last_per_sample_action_loss', None)
    if per_sample is None:
        return
    gt_actions   = getattr(bare_model, '_last_gt_action', None)    # [B, T_a, action_dim] cpu
    pred_actions = getattr(bare_model, '_last_pred_action', None)  # [B, T_a, action_dim] cpu
    for i, loss_val in enumerate(per_sample.tolist()):
        if loss_val > threshold:
            _log_high_loss_sample(
                step=global_step,
                episode_path=episode_paths[i] if i < len(episode_paths) else "?",
                horizon_frame_paths=horizon_frame_paths[i] if i < len(horizon_frame_paths) else [],
                loss=loss_val,
                gt=(gt_actions[i].tolist() if gt_actions is not None and i < len(gt_actions) else None),
                pred=(pred_actions[i].tolist() if pred_actions is not None and i < len(pred_actions) else None),
                log_dir=args.output_dir,
            )


# Running accumulator for task_video_drop_ratio — tracks cumulative drop fraction
# from the start of training (not just the current batch).
# Keys: 'sum' (total dropped-sample weight seen), 'count' (total batches seen).
_task_video_drop_stats: dict = {"sum": 0.0, "count": 0}


def _prepare_inputs_for_forward(inputs, tokenizer):
    """Shared pre-processing before every model forward call.

    1. Injects tokenizer (required for raw-image vision-token formatting).
    2. Renames 'continuous_action' → 'action' so the dataset key matches the
       Emu3MoE.forward() parameter name for the MAP decoder target.
    3. Logs static_keep_ratio to wandb and pops it — must never reach model(**inputs).
    4. Logs task_video_drop_ratio as a cumulative running average to wandb and pops it.
    """
    inputs['tokenizer'] = tokenizer
    if 'continuous_action' in inputs:
        inputs['action'] = inputs.pop('continuous_action')
    if 'static_keep_ratio' in inputs:
        ratio = inputs.pop('static_keep_ratio')
        if wandb.run is not None:
            wandb.log({'train/static_keep_ratio': ratio.item()})
    if 'task_video_drop_ratio' in inputs:
        ratio = inputs.pop('task_video_drop_ratio')
        _task_video_drop_stats['sum'] += ratio.item()
        _task_video_drop_stats['count'] += 1
        if wandb.run is not None:
            cumulative_ratio = _task_video_drop_stats['sum'] / _task_video_drop_stats['count']
            wandb.log({'train/task_video_drop_ratio': cumulative_ratio})


class CustomTrainer(WeightedSamplerTrainer):
    """
    Custom Trainer that passes tokenizer to model forward.

    This is required for raw_image mode where the model needs tokenizer
    to format vision tokens during forward pass.
    """

    def compute_loss(self, model, inputs, return_outputs=False):
        # Pop provenance metadata — must never reach model(**inputs).
        episode_paths       = inputs.pop('episode_paths', None)        # List[str] or None
        horizon_frame_paths = inputs.pop('horizon_frame_paths', None)  # List[List[str]] or None
        _prepare_inputs_for_forward(inputs, self.tokenizer)
        result = super().compute_loss(model, inputs, return_outputs)
        _trace_high_loss_samples(
            model, episode_paths, horizon_frame_paths,
            self.state.global_step, self.args,
        )
        return result


class CustomTrainerNoWeight(Trainer):
    """
    Custom Trainer that passes tokenizer to model forward,
    but uses the default HuggingFace DistributedSampler (no weighted sampling).
    """
    def create_scheduler(self, num_training_steps, optimizer=None):
        _patch_muon_optimizer_defaults(optimizer if optimizer is not None else self.optimizer)
        return super().create_scheduler(num_training_steps, optimizer=optimizer)

    def compute_loss(self, model, inputs, return_outputs=False):
        # Pop provenance metadata — must never reach model(**inputs).
        episode_paths       = inputs.pop('episode_paths', None)        # List[str] or None
        horizon_frame_paths = inputs.pop('horizon_frame_paths', None)  # List[List[str]] or None
        _prepare_inputs_for_forward(inputs, self.tokenizer)
        result = super().compute_loss(model, inputs, return_outputs)
        _trace_high_loss_samples(
            model, episode_paths, horizon_frame_paths,
            self.state.global_step, self.args,
        )
        return result


class ResyncScheduleFromArgsCallback(TrainerCallback):
    """
    After resume, HF reloads trainer_state.json and keeps checkpoint save_steps/logging_steps,
    ignoring new CLI values. Re-sync scheduling fields from TrainingArguments on train begin.
    """

    def on_train_begin(self, args, state, control, **kwargs):
        if args.save_steps is not None and args.save_steps >= 1:
            if state.save_steps != args.save_steps:
                _logging.info(
                    "[ResyncSchedule] save_steps: %s (checkpoint state) -> %s (from args)",
                    state.save_steps,
                    args.save_steps,
                )
            state.save_steps = args.save_steps
        if args.logging_steps is not None and args.logging_steps >= 1:
            state.logging_steps = args.logging_steps
        if args.eval_steps is not None and args.eval_steps >= 1:
            state.eval_steps = args.eval_steps


class MuonVerificationCallback(TrainerCallback):
    """
    Prints the ACTUAL DeepSpeed optimizer state after initialization.
    Verifies Muon parameters took effect (not just what we configured).
    Only logs on rank 0.

    After DS engine.py creates MuonWithAuxAdam (engine.py:1757-1762):
      - use_muon=True  group keys: params, lr (=muon_lr), momentum, weight_decay
      - use_muon=False group keys: params, lr (=adam_lr), betas, eps, weight_decay
    There is no separate 'muon_lr' key after initialization — it is absorbed into 'lr'.
    """

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        if dist.is_initialized() and dist.get_rank() != 0:
            return
        # After accelerator.prepare(), model is the DS engine
        zero_optimizer = getattr(model, 'optimizer', None)
        if zero_optimizer is None:
            _logging.warning(
                "[MuonVerify] No .optimizer on model — cannot verify. "
                "DeepSpeed may not have initialized correctly."
            )
            return
        # ZeRO-2 wrapper → .optimizer → raw MuonWithAuxAdam (or AdamW fallback)
        raw_optimizer = getattr(zero_optimizer, 'optimizer', zero_optimizer)
        _logging.info(f"[MuonVerify] ZeRO optimizer type : {zero_optimizer.__class__.__name__}")
        _logging.info(f"[MuonVerify] Raw optimizer type  : {raw_optimizer.__class__.__name__}")
        for i, group in enumerate(raw_optimizer.param_groups):
            use_muon = group.get('use_muon', 'N/A')
            if use_muon is True:
                # group['lr'] IS muon_lr — engine.py:1759 overwrites 'lr' with 'muon_lr' value
                _logging.info(
                    f"[MuonVerify] param_group[{i}] (Muon): "
                    f"n_params={len(group['params'])}, "
                    f"muon_lr={group.get('lr', 'N/A')}, "
                    f"muon_momentum={group.get('momentum', 'N/A')}, "
                    f"weight_decay={group.get('weight_decay', 'N/A')}"
                )
            else:
                _logging.info(
                    f"[MuonVerify] param_group[{i}] (Adam): "
                    f"n_params={len(group['params'])}, "
                    f"adam_lr={group.get('lr', 'N/A')}, "
                    f"betas={group.get('betas', 'N/A')}, "
                    f"eps={group.get('eps', 'N/A')}, "
                    f"weight_decay={group.get('weight_decay', 'N/A')}"
                )
        # Count model params by use_muon flag (set by DS set_optimizer_flags())
        inner_model = getattr(model, 'module', model)
        muon_count = sum(1 for p in inner_model.parameters() if getattr(p, 'use_muon', False))
        adam_count  = sum(1 for p in inner_model.parameters() if not getattr(p, 'use_muon', False))
        _logging.info(
            f"[MuonVerify] Parameters: use_muon=True → {muon_count}, use_muon=False → {adam_count}"
        )


@dataclass
class ModelArguments:
    model_name_or_path: Optional[str] = field(default="BAAI/Emu3-Gen")
    model_config_path: Optional[str] = field(default="pretrain/Emu3-Base")
    action_expert_type: str = field(
        default="none",
        metadata={"help": "Action decoder type: 'none' | 'flow_matching' | 'map' | 'reg'."}
    )
    action_dim: int = field(default=-1, metadata={"help": "Override action_dim in model config (e.g. 14 for dual-arm)."})
    map_decoder_embed_dim: int = field(default=-1, metadata={"help": "Override MAP decoder embed_dim (default 512)."})
    eoa_token_id: int = field(default=-1, metadata={"help": "Override eoa_token_id in model config."})
    action_loss_weight: float = field(default=-1.0, metadata={"help": "Override action_loss_weight in model config (>= 0 to activate)."})
    fm_n_latents: int = field(default=-1, metadata={"help": "Flow-matching MAP condition: number of latent tokens per pool (default 1)."})
    state_dim: int = field(
        default=0,
        metadata={
            "help": (
                "Proprioceptive state dimension for the action DiT state encoder. "
                "0 = disabled. MUST be set to a positive value when --joints True "
                "and --action_expert_type flow_matching are both active."
            )
        },
    )
    state_dropout_prob: float = field(
        default=0.0,
        metadata={"help": "GR00T-aligned state dropout: probability of replacing state token with mask_token during training. 0.0 = disabled."},
    )
    action_dit_use_vlln: bool = field(
        default=True,
        metadata={"help": "GR00T-aligned VLLN: apply LayerNorm to VL encoder_hidden_states before DiT cross-attention."},
    )
    action_dit_add_pos_embed: bool = field(
        default=True,
        metadata={"help": "GR00T-aligned learned position embedding added to action tokens before DiT. Disables DiT internal sinusoidal PE."},
    )
    action_dit_image_only_cross_attn: bool = field(
        default=False,
        metadata={"help": "If True, all DiT cross-attention blocks attend to image (visual) tokens only, "
                          "skipping the text-phase alternation in AlternateVLDiT."},
    )
    action_expert_layers: str = field(
        default='null',
        metadata={"help": (
            "JSON list of 0-based LLM layer indices to use for action expert conditioning. "
            "Must have >1 elements to enable multi-layer fusion (e.g. '[10,21,31]'). "
            "Default 'null' = use only the last layer (old behavior, no fusion module created)."
        )},
    )
    # Image reconstruction DiT (pixel-space, no VQ)
    img_recon_loss_weight: float = field(default=1.0, metadata={"help": "Weight for img_recon_loss."})
    img_recon_patch_size: int = field(default=8, metadata={"help": "Patch size (pixels) for img reconstruction."})
    img_recon_dit_num_layers: int = field(default=4, metadata={"help": "Img recon DiT depth."})
    img_recon_dit_num_heads: int = field(default=8, metadata={"help": "Img recon DiT heads."})
    img_recon_dit_head_dim: int = field(default=64, metadata={"help": "Img recon DiT head dim."})
    img_recon_save_freq: int = field(default=100, metadata={"help": "Save img_recon pred/gt visualization every N steps. 0=disabled."})
    freeze_llm: bool = field(
        default=False,
        metadata={"help": "If True, freeze the LLM backbone (embed_tokens + decoder layers + lm_head). "
                          "Only action expert modules (DiT, VLLN, state encoder, action encoder/decoder) are trained."},
    )
    use_lora: bool = field(
        default=False,
        metadata={"help": "Enable LoRA training via PEFT inject_adapter_in_model. "
                          "Only LoRA adapters + action expert modules are trained. "
                          "Requires: pip install peft. Mutually exclusive with --freeze_llm."},
    )
    lora_apply_to: str = field(
        default='["backbone"]',
        metadata={"help": (
            "JSON list of sections to apply LoRA to. "
            "Valid keys: 'backbone' (LLM attention layers), 'action' (action DiT). "
            "Example: '[\"backbone\"]' or '[\"backbone\", \"action\"]'."
        )},
    )
    lora_r: int = field(default=16, metadata={"help": "LoRA rank r."})
    lora_alpha: float = field(default=32.0, metadata={"help": "LoRA scaling alpha (scaling = alpha/r)."})
    lora_dropout: float = field(default=0.05, metadata={"help": "LoRA dropout probability on adapter input."})
    lora_backbone_target_modules: str = field(
        default="q_proj,k_proj,v_proj,o_proj",
        metadata={"help": "Comma-separated Linear leaf names to LoRA-ify in the LLM backbone."},
    )
    lora_action_target_modules: str = field(
        default="to_q,to_k,to_v",
        metadata={"help": "Comma-separated Linear leaf names to LoRA-ify in the action DiT."},
    )
    use_6d_rotation: bool = field(
        default=False,
        metadata={"help": (
            "If True, rotation action fields (follow_*_rotation) are converted from ZYX Euler "
            "[roll, pitch, yaw] to 6D rotation (first two columns of SO(3) matrix) during data "
            "loading. 6D values are naturally in [-1, 1] and require no normalization. "
            "action_dim must be updated accordingly (e.g. --action_dim 20 for dual-arm)."
        )},
    )


@dataclass
class DataArguments:
    data_path: Optional[str] = field(default=None)
    apply_loss_on_only_vision: bool = field(default=True)
    apply_loss_on_only_text: bool = field(default=False)
    apply_loss_on_only_action: bool = field(default=False) 
    ignore_index: int = field(default=-100)
    visual_token_pattern: str = field(default="<|visual token {token_id:0>6d}|>")
    codebook_size: Optional[int] = field(default=32768)
    frames: int = field(default=4)
    VL: bool = field(default=False)
    actions: bool = field(default=False)
    actions_format: str = field(default="openvla")
    action_frames: int = field(default=8)
    ref_action_frames: int = field(default=8)
    num_view_probs: str = field(default='{"1": 1.0}',
        metadata={"help": (
            "JSON string mapping view-count (int) to sampling probability. "
            "Example: '{\"1\": 0.5, \"2\": 0.5}' means 50%% chance of 1 view, "
            "50%% chance of 2 views. Replaces the old use_gripper boolean."
        )})
    action_tokenizer_path: Optional[str] = field(default=None)
    video_format: str = field(default=None)
    random_frame_sampling: bool = field(default=True)
    raw_image: bool = field(default=False)
    post_training: bool = field(default=False)
    datasets_weight: bool = field(default=False)
    without_text: bool = field(default=False)
    real_robot: bool = field(default=False)
    with_cot: bool = field(default=False)
    enable_task_filter: bool = field(default=True)
    enable_coarse_task_resample: bool = field(
        default=True,
        metadata={"help": "Enable coarse task-category resampling (pick/beat/stir/...)."},
    )
    coarse_task_resample_alpha: float = field(
        default=0.5,
        metadata={"help": "Coarse resampling strength: weight ~ (1/count)**alpha."},
    )
    task_video_drop_prob: float = field(default=0.0)
    task_text_drop_prob: float = field(
        default=0.5,
        metadata={"help": "Probability of omitting the task instruction when a reference video is available."},
    )
    action_weight: float = field(default=0.0, metadata={"help": "Loss weight for action tokens (0.0 = disabled)."})
    agent_img_weight: float = field(default=-1.0, metadata={"help": "Loss weight for agent image tokens. -1 = use dataset default (AGENT_IMG_WEIGHT=1.0)."})
    action_padding: bool = field(default=True)
    data_format: str = field(default="pkl")  # Options: "pkl", "json"
    sequence_order: str = field(
        default="aligned",
        metadata={"help": (
            "Token arrangement order per agent step. "
            "'aligned': image_i → fm_i → action_i (train/datasets.py). "
            "'lagged': step0: image_0 → fm_0; step i>0: image_i → action_{i-1} → fm_i (Comparison/datasets.py)."
        )}
    )
    next_special: Optional[str] = field(
        default=None,
        metadata={"help": (
            "Only active with sequence_order='lagged'. "
            "None = disabled (original lagged mode, no replacement). "
            "'special' = replace next_obs input_ids with next_obs_token_id (K identical special tokens, original behavior). "
            "'current' = replace next_obs input_ids with current_obs visual tokens (position-matched; "
            "model learns per-patch frame-to-frame delta prediction). "
            "Labels always keep actual next_obs visual token IDs. "
            "Both 'special' and 'current' enable fast inference prefill, skipping autoregressive visual token generation. "
            "eoa_obs_token shifts to after next_obs (eoa_step=1) in both modes."
        )}
    )
    enable_img_reconstruction: bool = field(
        default=False,
        metadata={"help": "Emit next_obs raw images in dataset for pixel-space img_recon_loss."}
    )
    exclude_episode_json: Optional[str] = field(
        default=None,
        metadata={"help": (
            "Comma-separated path(s) to JSON file(s), each containing a list of episode paths "
            "to exclude from training (same format as data_path JSON: a JSON list of path strings). "
            "Multiple files are unioned. Only applies to data_format='json'. "
            "Matched against original_path of each item."
        )}
    )
    skip_no_action: bool = field(
        default=False,
        metadata={"help": "If True, resample when an episode has no action data instead of raising."}
    )
    agent_image_pixels: int = field(
        default=IMAGE_MIN_PIXELS,
        metadata={"help": "Pixel count for agent images; smart_resize target (min==max). Default 128×128=16384."}
    )
    task_video_pixels: int = field(
        default=IMAGE_MIN_PIXELS,
        metadata={"help": "Pixel count for task video frames; smart_resize target (min==max). Default 128×128=16384."}
    )
    use_augmentation: bool = field(
        default=False,
        metadata={"help": (
            "If True, apply color jitter + Gaussian blur + random crop+resize to agent images "
            "and task video frames during training. Agent and task video augmentation parameters "
            "are sampled independently but applied consistently across all frames/views within "
            "each stream."
        )}
    )
    joint_action_mapping_dir: str = field(
        default='data/joint_action_mapping',
        metadata={"help": "Directory containing per-dataset *_joint_action_mapping.json files."}
    )
    cam_mapping_dir: str = field(
        default='data/cam_mapping',
        metadata={"help": "Directory containing per-dataset *_cam_mapping.json files for view selection."}
    )
    joints: bool = field(
        default=False,
        metadata={"help": "If True, discretize joint state into 192 tokens and prepend to text prefix (after instruction, before agent obs)."}
    )
    use_relative_action: bool = field(
        default=False,
        metadata={"help": "If True, compute relative 6D actions (T_rel + axis-angle) online from raw follow_ fields, replacing absolute action_data. JSON mode only."}
    )
    remove_static_frames: bool = field(
        default=False,
        metadata={"help": "If True, filter frames where neither arm moves beyond threshold (uses relative-action magnitude). JSON mode only."}
    )
    static_rot_threshold: float = field(
        default=0.02,
        metadata={"help": "Axis-angle magnitude threshold (radians) for static-frame removal. Frame kept if any arm exceeds this."}
    )
    static_trans_threshold: float = field(
        default=0.002,
        metadata={"help": "Translation magnitude threshold (metres) for static-frame removal. Frame kept if any arm exceeds this."}
    )
    static_gripper_threshold: float = field(
        default=0.0,
        metadata={"help": "Absolute change threshold for gripper / other action fields during static-frame removal. Frame t is kept if |raw[t+1] - raw[t]| > this value for any gripper column. 0.0 (default) disables gripper-based retention."}
    )
    use_indicator_prompt: bool = field(
        default=False,
        metadata={"help": (
            "If True, prepend an indicator word into predict_prefix. "
            "By default loads per-episode indicator.json (key 'indicator', frame → 'positive'|'negative'). "
            "If use_indicator_positive is also True, skip indicator.json and always use 'positive'. "
            "use_indicator_prompt is persisted in model config; use_indicator_positive is training-only."
        )},
    )
    use_indicator_positive: bool = field(
        default=False,
        metadata={"help": (
            "Only when use_indicator_prompt=True: skip indicator.json and always inject 'positive' in "
            "predict_prefix. Ignored when use_indicator_prompt=False. Not saved to model config."
        )},
    )
    encode_action_horizon: bool = field(
        default=False,
        metadata={"help": (
            "If True, prepend 'action step: N' text before each [BOA] token in the training sequence, "
            "where N = action_frames_per_step[i] for step i. Allows the LLM to generate the action "
            "horizon at inference time, so the action expert can use the correct number of frames. "
            "Intended for use with align_video (task_video_drop_prob < 1.0) where N varies per sample. "
            "Persisted in model config.json for eval-time parsing."
        )},
    )
    delta_joint_pos_norm_dir: str = field(
        default='data/normalized',
        metadata={"help": "Directory containing {dataset_name}_normalized.json files for delta_joint_pos normalization"}
    )


@dataclass
class TrainingArguments(tf.TrainingArguments):
    report_to: List[str] = field(default_factory=list)
    remove_unused_columns: bool = field(default=False)
    min_learning_rate: Optional[float] = field(default=None)
    attn_type: Optional[str] = field(default="fa2")
    image_area: Optional[int] = field(default=None)
    max_position_embeddings: Optional[int] = field(default=None)
    from_scratch: bool = field(default=False)
    dataloader_num_workers: Optional[int] = field(default=0)
    dataloader_persistent_workers: bool = field(default=True)
    enable_attn_logging: bool = field(default=False)
    high_action_loss_threshold: float = field(
        default=-1.0,
        metadata={"help": (
            "Per-sample xpred_action_loss above this value triggers a warning + JSONL entry "
            "in {output_dir}/high_action_loss_samples.jsonl with episode path and horizon "
            "frame paths. Negative disables tracing (default)."
        )},
    )

def load_model(model_args, model_config, training_args):
    """
    Load model based on whether to train from scratch or fine-tune from a pre-trained model.
    """
    if training_args.from_scratch:
        model_config.torch_dtype = torch.bfloat16 if training_args.bf16 else None
        model_config.attn_implementation = "flash_attention_2" if training_args.attn_type == "fa2" else None
        return Emu3MoE(config=model_config)
    else:
        return Emu3MoE.from_pretrained(
            model_args.model_name_or_path,
            config=model_config,
            attn_implementation="flash_attention_2" if training_args.attn_type == "fa2" else None,
            torch_dtype=torch.bfloat16 if training_args.bf16 else None,
        )

def get_dataset(data_args, tokenizer):
    """
    Initialize coarse-resample training dataset.
    """
    return Emu3SFTDatasetCoarseResample(data_args, tokenizer=tokenizer)

def get_dataset_split(data_args, tokenizer):
    """
    Initialize and return the training dataset.
    """
    full_dataset = Emu3SFTDatasetCoarseResample(data_args, tokenizer=tokenizer)
    # 自动划分 90% train, 10% val
    split = full_dataset.train_test_split(test_size=0.05, seed=42)
    return split["train"], split["test"]

def create_image_collator(tokenizer, data_args=None):
    """
    创建 ImageLoadingCollator（用于 raw_image 模式）。

    Args:
        tokenizer: Tokenizer（用于获取 pad_token_id）
        data_args: DataArguments（用于读取 agent_image_pixels / task_video_pixels）

    Returns:
        ImageLoadingCollator 实例
    """
    from training.collator import ImageLoadingCollator

    agent_pixels = data_args.agent_image_pixels if data_args is not None else IMAGE_MIN_PIXELS
    task_pixels  = data_args.task_video_pixels  if data_args is not None else IMAGE_MIN_PIXELS

    print("="*80)
    print("🔧 Creating ImageLoadingCollator:")
    print(f"   agent_image_pixels = {agent_pixels}")
    print(f"   task_video_pixels  = {task_pixels}")
    print("   worker-side normalize: Dataset workers return Tensor[C,H,W]")
    print("   collator role: padding + pass-through only")
    print("="*80)

    return ImageLoadingCollator(
        pad_token_id=tokenizer.pad_token_id
    )

def update_configs(model_config, args, fields):
    cross_update = lambda a, b, field_name: (
        setattr(b, field_name, getattr(a, field_name))
        if getattr(b, field_name, None) is None else
        setattr(a, field_name, getattr(b, field_name))
    )

    for f in fields:
        cross_update(model_config, args, f)

def train():
    """
    Main function to train the model.
    """
    # Parse arguments
    parser = tf.HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()
    if not 0.0 <= data_args.task_text_drop_prob <= 1.0:
        parser.error("--task_text_drop_prob must be between 0 and 1.")
    # Seed new action expert and fusion weights before Trainer receives the model.
    tf.set_seed(training_args.seed)

    # Set environment variable for WANDB logging
    os.environ["WANDB_DIR"] = osp.join(training_args.output_dir, "wandb")
    
    # 显式初始化 wandb（确保 wandb.run 在模型 forward 中可用）
    if "wandb" in training_args.report_to:
        # 只在主进程初始化 wandb
        is_main_process = not dist.is_initialized() or dist.get_rank() == 0
        
        if is_main_process:
            # 检查是否已经初始化
            if wandb.run is None:
                wandb.init(
                    project=os.environ.get("WANDB_PROJECT", "default_project"),
                    name=training_args.run_name,
                    dir=os.environ.get("WANDB_DIR", "./wandb"),
                    config={
                        "learning_rate": training_args.learning_rate,
                        "batch_size": training_args.per_device_train_batch_size,
                        "gradient_accumulation_steps": training_args.gradient_accumulation_steps,
                        "max_steps": training_args.max_steps,
                        "task_text_drop_prob": data_args.task_text_drop_prob,
                        "enable_attn_logging": training_args.enable_attn_logging,
                    }
                )
                print(f"✅ Wandb initialized: project={wandb.run.project}, name={wandb.run.name}")
            else:
                print(f"✅ Wandb already initialized: {wandb.run}")
    
    # Load model configuration and tokenizer
    model_config = Emu3MoEConfig.from_pretrained(model_args.model_config_path)
    update_configs(model_config, training_args, ["image_area", "max_position_embeddings", "enable_attn_logging"])
    if training_args.min_learning_rate is not None:
        training_args.lr_scheduler_kwargs["min_lr"] = training_args.min_learning_rate
    tokenizer = Emu3Tokenizer.from_pretrained(
        model_args.model_name_or_path,
        model_max_length=training_args.max_position_embeddings,
        padding_side="right",
        use_fast=False,
    )

    # Vision tokenizer config — always set so config.json is complete.
    if data_args.raw_image:
        model_config.enable_vision_tokenizer = True
        model_config.vision_tokenizer_path = "checkpoints/Emu3_VisionTokenizer"
        model_config.visual_token_pattern = data_args.visual_token_pattern

        placeholder_str = data_args.visual_token_pattern.format(token_id=0)
        placeholder_ids = tokenizer.encode(placeholder_str, add_special_tokens=False)
        placeholder_id = placeholder_ids[0]
        model_config.vision_placeholder_token_id = placeholder_id

        print("="*80)
        print("✅ Vision Tokenizer Configuration:")
        print(f"   Placeholder string: '{placeholder_str}'")
        print(f"   Placeholder token ID: {placeholder_id}")
        print(f"   Full encoded IDs: {placeholder_ids}")
        print("="*80)
    else:
        model_config.enable_vision_tokenizer = False

    # Apply action expert type override (CLI wins over JSON config).
    _aet = model_args.action_expert_type.lower()
    if _aet == "flow_matching":
        model_config.action_experts = True
        model_config.use_map_decoder = False
    elif _aet == "reg":
        # reg reuses the same AlternateVLDiT init path as flow_matching.
        model_config.action_experts = True
        model_config.use_map_decoder = False
    elif _aet == "x_prediction":
        # x_prediction reuses the same AlternateVLDiT path as flow_matching but
        # trains the model to predict x₀ (clean action) instead of velocity.
        model_config.action_experts = True
        model_config.use_map_decoder = False
    elif _aet == "map":
        model_config.action_experts = False
        model_config.use_map_decoder = True
    elif _aet == "none":
        model_config.action_experts = False
        model_config.use_map_decoder = False
    else:
        raise ValueError(
            f"Unknown action_expert_type '{_aet}'. "
            "Choose 'none', 'flow_matching', 'x_prediction', 'reg', or 'map'."
        )
    # Always persist action_expert_type into config.json for eval-time dispatch.
    model_config.action_expert_type = _aet
    # Persist encode_action_horizon so eval wrappers know whether to parse horizon text.
    model_config.encode_action_horizon = data_args.encode_action_horizon
    # Persist sequence_order so eval wrappers can auto-read it without --predict_type.
    model_config.sequence_order = data_args.sequence_order
    # Persist next_special so eval wrappers auto-switch to prefill mode.
    model_config.next_special = data_args.next_special
    if model_args.action_dim > 0:
        model_config.action_dim = model_args.action_dim
        if hasattr(model_config, 'action_config') and isinstance(model_config.action_config, dict):
            model_config.action_config['action_dim'] = model_args.action_dim
    if model_args.map_decoder_embed_dim > 0:
        model_config.map_decoder_embed_dim = model_args.map_decoder_embed_dim
    if model_args.eoa_token_id > 0:
        model_config.eoa_token_id = model_args.eoa_token_id
    if model_args.action_loss_weight >= 0:
        model_config.action_loss_weight = model_args.action_loss_weight
    if model_args.fm_n_latents > 0:
        model_config.fm_n_latents = model_args.fm_n_latents
    # action_frames: write DataArguments value into model config so it is
    # saved in config.json and available to __init__ at load time.
    model_config.action_frames = data_args.action_frames
    model_config.ref_action_frames = data_args.ref_action_frames
    # Image pixel counts: persist so eval can reproduce training resize without CLI args.
    model_config.agent_image_pixels = data_args.agent_image_pixels
    model_config.task_video_pixels  = data_args.task_video_pixels

    # State conditioning: use_state mirrors --joints; hard-fail early if state_dim is missing.
    model_config.use_state = data_args.joints   # authoritative on/off switch (persisted in config.json)
    if data_args.joints and model_config.action_experts:
        assert model_args.state_dim > 0, (
            f"--joints True + --action_expert_type {_aet} requires --state_dim N (N > 0). "
            "Set --state_dim to the proprioceptive dimension of your robot state "
            "(e.g. --state_dim 14 for dual-arm 6D+gripper x2)."
        )
    # Always write state_dim into model config (persisted in config.json; 0 when joints=False).
    model_config.state_dim = model_args.state_dim

    # GR00T-aligned action DiT features (persisted in config.json).
    model_config.state_dropout_prob = model_args.state_dropout_prob
    model_config.action_dit_use_vlln = model_args.action_dit_use_vlln
    model_config.action_dit_add_pos_embed = model_args.action_dit_add_pos_embed
    model_config.action_dit_image_only_cross_attn = model_args.action_dit_image_only_cross_attn

    # Image reconstruction DiT (pixel-space, no VQ).
    # enable_img_reconstruction comes from DataArguments (controls data pipeline),
    # but is also written to model_config for the model __init__.
    model_config.enable_img_reconstruction = data_args.enable_img_reconstruction
    model_config.img_recon_loss_weight     = model_args.img_recon_loss_weight
    model_config.img_recon_patch_size      = model_args.img_recon_patch_size
    model_config.img_recon_dit_num_layers  = model_args.img_recon_dit_num_layers
    model_config.img_recon_dit_num_heads   = model_args.img_recon_dit_num_heads
    model_config.img_recon_dit_head_dim    = model_args.img_recon_dit_head_dim
    model_config.img_recon_save_freq       = model_args.img_recon_save_freq

    # Multi-layer hidden state fusion (persisted in config.json; auto-loaded at eval).
    # 'null' → leave as None (default single-layer behavior).
    # '[10,21,31]' → parse to List[int], write to config; Emu3MoE.__init__ asserts K>1.
    if model_args.action_expert_layers != 'null':
        import json as _json
        _layers = _json.loads(model_args.action_expert_layers)
        assert isinstance(_layers, list) and all(isinstance(x, int) for x in _layers), (
            f"action_expert_layers must be a JSON list of integers, got: {model_args.action_expert_layers}"
        )
        assert len(_layers) > 1, (
            f"action_expert_layers must have >1 elements to enable multi-layer fusion "
            f"(got {_layers}). Use 'null' for default single-layer behavior."
        )
        model_config.action_expert_layers = _layers
        print(f"[ActionExpert] Multi-layer fusion: action_expert_layers={_layers}", flush=True)
    # else: leave model_config.action_expert_layers as None (set by Emu3Config default)

    # 6D rotation representation (persisted in config.json for eval-time reconstruction).
    # use_6d_rotation lives only in ModelArguments to avoid argparse flag collision;
    # propagate it to data_args so the dataset loader can read self.use_6d_rotation.
    data_args.use_6d_rotation = model_args.use_6d_rotation
    model_config.use_6d_rotation = model_args.use_6d_rotation

    # Persist relative-action flags so eval can reproduce training's norm convention.
    model_config.use_relative_action      = data_args.use_relative_action
    model_config.use_indicator_prompt     = bool(data_args.use_indicator_prompt)
    model_config.action_downsample_factor = dict(ACTION_DOWNSAMPLE_FACTOR)

    print(
        f"[ActionExpert] type={_aet}  "
        f"action_experts={model_config.action_experts}  "
        f"use_map_decoder={model_config.use_map_decoder}  "
        f"action_dim={getattr(model_config, 'action_dim', '?')}  "
        f"action_frames={model_config.action_frames}  "
        f"ref_action_frames={model_config.ref_action_frames}  "
        f"action_loss_weight={getattr(model_config, 'action_loss_weight', None)}"
    )

    # Initialize model
    model = load_model(model_args, model_config, training_args)
    model.trace_action_loss = training_args.high_action_loss_threshold >= 0

    # ── Inject vision_tokenizer in true fp32 OUTSIDE HuggingFace dtype context ──
    # REASON: from_pretrained(torch_dtype=bfloat16) sets torch.set_default_dtype(bfloat16)
    # for the entire __init__, so any nested from_pretrained() inside __init__ loads
    # VQGAN weights in bfloat16.  We must reload here, after that context has exited,
    # to guarantee true float32 VQGAN weights and ~98% token match rate.
    if data_args.raw_image and getattr(model_config, 'enable_vision_tokenizer', False):
        model.inject_vision_tokenizer(model_config.vision_tokenizer_path)

    # ── Optionally freeze LLM backbone or enable LoRA training ──────────────
    if model_args.use_lora:
        if model_args.freeze_llm:
            import logging as _log
            _log.warning(
                "[train] --freeze_llm is ignored when --use_lora True. "
                "LoRA mode handles parameter freezing explicitly."
            )
        import json as _json
        _lora_apply_to = _json.loads(model_args.lora_apply_to)
        assert isinstance(_lora_apply_to, list) and len(_lora_apply_to) > 0, (
            f"lora_apply_to must be a non-empty JSON list, got: {model_args.lora_apply_to!r}"
        )
        model.apply_lora(
            lora_apply_to                = _lora_apply_to,
            lora_r                       = model_args.lora_r,
            lora_alpha                   = model_args.lora_alpha,
            lora_dropout                 = model_args.lora_dropout,
            lora_backbone_target_modules = [s.strip() for s in model_args.lora_backbone_target_modules.split(",")],
            lora_action_target_modules   = [s.strip() for s in model_args.lora_action_target_modules.split(",")],
        )
    elif model_args.freeze_llm:
        model.freeze_llm_backbone()

    # Initialize dataset
    train_dataset = get_dataset(data_args, tokenizer)
    model.config.dataset_fps = dict(train_dataset.dataset_fps)

    # 新增：创建 collator（如果使用 raw_image 模式）
    if data_args.raw_image:
        data_collator = create_image_collator(tokenizer, data_args=data_args)
    else:
        data_collator = None  # 使用默认 collator

    # 选择 Trainer 类型
    # raw_image 模式需要 CustomTrainer（在 compute_loss 中注入 tokenizer 到 forward）
    # 在 raw_image 基础上，datasets_weight 决定 CustomTrainer 是否使用加权 DataLoader
    # 若未开启 raw_image，则仅根据 datasets_weight 选择是否加权采样
    if data_args.raw_image:
        if data_args.datasets_weight:
            # CustomTrainer 继承自 WeightedSamplerTrainer，同时注入 tokenizer + 加权采样
            trainer_cls = CustomTrainer
        else:
            # 只需要注入 tokenizer，不需要加权采样
            trainer_cls = CustomTrainerNoWeight
    elif data_args.datasets_weight:
        trainer_cls = WeightedSamplerTrainer
    else:
        trainer_cls = tf.Trainer
    
    # 初始化 Trainer
    trainer = trainer_cls(
        model=model,
        args=training_args,
        train_dataset=train_dataset, 
        tokenizer=tokenizer,
        data_collator=data_collator,
    )

    if _muon_orig is not None and "muon" in str(training_args.optim).lower():
        trainer.add_callback(MuonVerificationCallback())
    trainer.add_callback(ResyncScheduleFromArgsCallback())

    # Set img_recon save directory (uses output_dir basename as EXP_NAME)
    if data_args.enable_img_reconstruction:
        model.set_img_recon_save_dir(training_args.output_dir)

    # Resume training: explicit path > auto latest in output_dir > fresh start
    if training_args.resume_from_checkpoint is not None:
        _logging.info(
            "[train] Resuming from explicit checkpoint: %s",
            training_args.resume_from_checkpoint,
        )
        trainer.train(resume_from_checkpoint=training_args.resume_from_checkpoint)
    elif list(pathlib.Path(training_args.output_dir).glob("checkpoint-*")):
        _logging.info(
            "[train] Resuming from latest checkpoint in output_dir: %s",
            training_args.output_dir,
        )
        trainer.train(resume_from_checkpoint=True)
    else:
        trainer.train()

    # Save model and training state
    trainer.save_state()
    torch.cuda.synchronize()
    trainer.save_model(training_args.output_dir)

if __name__ == "__main__":
    train()
