"""
Image Loading Collator for Raw Image Mode

This collator receives worker-side normalized image tensors and:
1. Performs batch padding for text sequences
2. Passes through raw_images as List[List[Tensor[C,H,W]]] for Model forward

Unified list pipeline: images are always stored as a list of per-frame [C,H,W] tensors,
regardless of whether all frames share the same spatial resolution. The model forward
applies shape-grouped batching to encode each resolution group efficiently with the VQGAN.
"""

import torch
from typing import List, Dict, Any


class ImageLoadingCollator:
    """
    Main process collator: receives normalized tensors from Dataset workers and batches them.

    Key points:
    - Dataset already did smart_resize + normalization in workers (no CUDA)
    - This collator only aggregates tensors and pads text fields
    - Images stored as List[List[Tensor[C,H,W]]] — one outer list per sample,
      one inner list per frame.  Frames may have different spatial dims (agent vs task video).
    """

    def __init__(self, pad_token_id=0):
        """
        Args:
            pad_token_id: Token ID for padding text sequences
        """
        self.pad_token_id = pad_token_id

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Collate a batch of samples.

        Args:
            batch: List[Dict] from Dataset.__getitem__
                Each item may contain:
                - input_ids: torch.Tensor
                - labels: torch.Tensor
                - attention_mask: torch.Tensor (optional)
                - loss_weights: torch.Tensor (optional, for weighted loss)
                - token_type_ids: torch.Tensor (optional, for token type tracking)
                - resized_images: List[Tensor[C,H,W]] (optional, only in raw_image mode)

        Returns:
            Dict with collated data:
                - input_ids: [B, S]
                - labels: [B, S]
                - attention_mask: [B, S]
                - loss_weights: [B, S] (only if present in batch)
                - token_type_ids: [B, S] (only if present in batch)
                - raw_images: List[List[Tensor[C,H,W]]] — per-sample list of per-frame tensors;
                    len(raw_images[b]) is the frame count for sample b (no padding, no num_images needed)
        """
        all_raw_images = []
        all_input_ids = []
        all_labels = []
        all_attention_masks = []
        all_loss_weights = []
        all_token_type_ids = []
        all_actions = []
        all_agent_obs_start = []
        all_robot_states = []
        all_static_keep_ratios = []
        all_task_video_drop_ratios = []
        all_episode_paths: list = []
        all_horizon_frame_paths: list = []

        for item in batch:
            # Images must already be normalized in workers.
            if 'resized_images' in item and item['resized_images']:
                pixel_values_list = []
                for img_value in item['resized_images']:
                    if not isinstance(img_value, torch.Tensor):
                        raise TypeError(
                            "ImageLoadingCollator expected worker-side normalized torch.Tensor "
                            f"images, got {type(img_value)} instead."
                        )
                    assert img_value.ndim == 3, (
                        f"Expected raw image tensor shape [C, H, W], got {tuple(img_value.shape)}"
                    )
                    pixel_values_list.append(img_value)

                # Unified list pipeline: always keep as List[Tensor[C,H,W]].
                # Shape-grouped batching in model forward handles both uniform-resolution
                # (one group, same batch efficiency) and mixed-resolution (multiple groups).
                all_raw_images.append(pixel_values_list)
            else:
                # No images for this sample.
                all_raw_images.append([])

            # 收集其他字段
            all_input_ids.append(item['input_ids'])
            all_labels.append(item.get('labels', item['input_ids'].clone()))
            all_attention_masks.append(
                item.get('attention_mask', torch.ones_like(item['input_ids']))
            )

            # 收集 loss_weights 和 token_type_ids（如果存在）
            if 'loss_weights' in item:
                all_loss_weights.append(item['loss_weights'])
            if 'token_type_ids' in item:
                all_token_type_ids.append(item['token_type_ids'])
            if 'continuous_action' in item:
                all_actions.append(item['continuous_action'])
            if 'agent_obs_start' in item:
                all_agent_obs_start.append(item['agent_obs_start'])
            if 'joint_data' in item:
                all_robot_states.append(item['joint_data'])  # [D_joint]
            if 'static_keep_ratio' in item:
                all_static_keep_ratios.append(item['static_keep_ratio'])
            if 'task_video_drop_ratio' in item:
                all_task_video_drop_ratios.append(item['task_video_drop_ratio'])
            if 'episode_path' in item:
                all_episode_paths.append(item['episode_path'])
            if 'horizon_frame_paths' in item:
                all_horizon_frame_paths.append(item['horizon_frame_paths'])

        # Padding text sequences
        input_ids = self._pad_and_stack(all_input_ids, pad_value=self.pad_token_id)
        labels = self._pad_and_stack(all_labels, pad_value=-100)
        attention_mask = self._pad_and_stack(all_attention_masks, pad_value=0)

        result = {
            'input_ids': input_ids,
            'labels': labels,
            'attention_mask': attention_mask,
        }

        # 只在有图像时添加 raw_images（len(raw_images[b]) 即为帧数，无需额外的 num_images）
        if any(len(imgs) > 0 for imgs in all_raw_images):
            result['raw_images'] = all_raw_images

        # 添加 loss_weights 和 token_type_ids（如果存在）
        if all_loss_weights:
            result['loss_weights'] = self._pad_and_stack(all_loss_weights, pad_value=0.0)
        if all_token_type_ids:
            result['token_type_ids'] = self._pad_and_stack(all_token_type_ids, pad_value=0)

        # 添加连续 action tensor 用于 action expert flow matching
        # shape: [B, action_frames, action_dim]，所有样本形状一致，直接 stack
        if all_actions:
            result['action'] = torch.stack(all_actions, dim=0)

        # Agent observation start position [B] — first token index after "Agent Image Begin"
        if all_agent_obs_start:
            result['agent_obs_start'] = torch.stack(all_agent_obs_start, dim=0)  # [B]

        # Proprioceptive robot state [B, D_joint] — present only when --joints True.
        # Passed to Emu3MoE.forward() as robot_state for the action DiT state encoder.
        if all_robot_states:
            result['robot_state'] = torch.stack(all_robot_states, dim=0)  # [B, D_joint]

        # Current/next_obs raw images for pixel-space img_recon_loss.
        # Each sample: List[n_views] of Tensor[3, H, W] → stack → [n_views, 3, H, W]
        # Stack across batch → [B, n_views, 3, H, W].
        if batch and 'current_obs_raw_images' in batch[0]:
            result['current_obs_images'] = torch.stack(
                [torch.stack(s['current_obs_raw_images']) for s in batch]
            )  # [B, n_views, 3, H, W]
        if batch and 'next_obs_raw_images' in batch[0]:
            result['next_obs_images'] = torch.stack(
                [torch.stack(s['next_obs_raw_images']) for s in batch]
            )  # [B, n_views, 3, H, W]

        # Batch-mean fraction of frames retained after static-frame removal.
        # Consumed and logged by the trainer; never passed to the model.
        if all_static_keep_ratios:
            result['static_keep_ratio'] = torch.stack(all_static_keep_ratios).mean()  # scalar

        # Batch-mean fraction of samples where task video was dropped (0.0 = all used, 1.0 = all dropped).
        if all_task_video_drop_ratios:
            result['task_video_drop_ratio'] = torch.stack(all_task_video_drop_ratios).mean()  # scalar

        # Episode provenance for high-loss sample tracing — kept as Python lists (never hit model).
        if all_episode_paths:
            result['episode_paths'] = all_episode_paths          # List[str], len=B
        if all_horizon_frame_paths:
            result['horizon_frame_paths'] = all_horizon_frame_paths  # List[List[str]], len=B

        # action_component_slices is identical for every sample in the batch (same dataset layout).
        # Forward from the first item that carries it; passed to model.forward() for wandb logging.
        if batch and 'action_component_slices' in batch[0]:
            result['action_component_slices'] = batch[0]['action_component_slices']

        return result

    def _pad_and_stack(self, tensors: List[torch.Tensor], pad_value) -> torch.Tensor:
        """
        Pad tensors to same length and stack.

        Args:
            tensors: List of 1D tensors with varying lengths
            pad_value: Value to use for padding (int or float)

        Returns:
            Stacked tensor [B, max_len]
        """
        max_len = max(t.shape[0] for t in tensors)
        padded = []
        for t in tensors:
            if t.shape[0] < max_len:
                padding = torch.full(
                    (max_len - t.shape[0],),
                    pad_value,
                    dtype=t.dtype
                )
                t = torch.cat([t, padding], dim=0)
            padded.append(t)
        return torch.stack(padded, dim=0)
