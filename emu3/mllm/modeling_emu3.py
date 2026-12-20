# coding=utf-8
# Copyright 2024 The Emu team, BAAI and The HuggingFace Inc. team. All rights reserved.
#
# This code is based on EleutherAI's GPT-NeoX library and the GPT-NeoX
# and OPT implementations in this library. It has been modified from its
# original forms to accommodate minor architectural differences compared
# to GPT-NeoX and OPT used by the Meta AI team that trained the model.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# Modified for DIG from UniVLA's Emu3 model to fuse hidden states, condition
# actions on robot state and train the action expert alongside token prediction.
#
# Adapted from https://github.com/huggingface/transformers/blob/52daf4ec768fb9ffe84a0c373834172a7c54aecc/src/transformers/models/llama/modeling_llama.py
#
""" PyTorch Emu3 model."""
import logging
import math
import warnings
import numpy as np
from typing import List, Optional, Tuple, Union

import torch
import torch.nn.functional as F
import torch.utils.checkpoint
from torch import nn
from torch.nn import BCEWithLogitsLoss, CrossEntropyLoss, MSELoss

from transformers.activations import ACT2FN
from transformers.cache_utils import Cache, DynamicCache
from transformers.modeling_attn_mask_utils import (
    AttentionMaskConverter,
    _prepare_4d_attention_mask,
    _prepare_4d_causal_attention_mask,
    _prepare_4d_causal_attention_mask_for_sdpa,
)
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast, SequenceClassifierOutputWithPast
from transformers.modeling_utils import PreTrainedModel
from transformers.pytorch_utils import ALL_LAYERNORM_LAYERS, is_torch_greater_or_equal_than_1_13
from transformers.utils import (
    add_start_docstrings,
    add_start_docstrings_to_model_forward,
    is_flash_attn_2_available,
    is_flash_attn_greater_or_equal_2_10,
    logging,
    replace_return_docstrings,
)
from transformers.utils.import_utils import is_torch_fx_available
from .configuration_emu3 import Emu3Config
from ..tokenizer.modeling_emu3visionvq import Emu3VisionVQModel
from .transformer_utils import MAPBlock

import wandb
import torch.distributed as dist


if is_flash_attn_2_available():
    from flash_attn import flash_attn_func, flash_attn_varlen_func
    from flash_attn.bert_padding import index_first_axis, pad_input, unpad_input  # noqa

import sys
import os
from pathlib import Path
from models.policy_head.noise_schedulers import FlowMatchingScheduler
from models.policy_head.dit import AlternateVLDiT
from models.constants import (
    TOKEN_TYPE_VIDEO, TOKEN_TYPE_IMG, TOKEN_TYPE_ACTION, TOKEN_TYPE_PROG,
    TOKEN_TYPE_CURRENT_OBS, TOKEN_TYPE_NEXT_OBS,
)


# ---------------------------------------------------------------------------
# GR00T-aligned Action Expert helper modules
# ---------------------------------------------------------------------------

class SinusoidalTimestepEmbedding(nn.Module):
    """Sinusoidal positional encoding for discretized timestep τ.

    Converts a batch of integer timestep indices into per-token sinusoidal
    embeddings, then expands along the action sequence dimension.

    This mirrors GR00T's SinusoidalPositionalEncoding in
    embodiment_conditioned_mlp.py, but accepts already-discretized indices
    and directly broadcasts to the action sequence length.

    Args:
        embedding_dim: Output feature size (must be even).
    """

    def __init__(self, embedding_dim: int):
        super().__init__()
        self.embedding_dim = embedding_dim

    def forward(self, t_disc: torch.Tensor, seq_len: int) -> torch.Tensor:
        """
        Args:
            t_disc:  [B] int  — discretized timestep index per batch element.
            seq_len: T_a      — action sequence length (used for broadcast).
        Returns:
            [B, seq_len, embedding_dim] sinusoidal embedding.
        """
        half = self.embedding_dim // 2
        # Log-spaced frequencies identical to standard sinusoidal PE.
        freqs = torch.exp(
            -math.log(10000.0)
            * torch.arange(half, dtype=torch.float32, device=t_disc.device)
            / max(half - 1, 1)
        )                                           # [half]
        t_float = t_disc.float().unsqueeze(1)       # [B, 1]
        args = t_float * freqs.unsqueeze(0)         # [B, half]
        emb = torch.cat([args.sin(), args.cos()], dim=-1)  # [B, embedding_dim]
        emb = emb.unsqueeze(1).expand(-1, seq_len, -1)     # [B, seq_len, embedding_dim]
        return emb


class ActionEncoder(nn.Module):
    """Single-embodiment action encoder (simplified GR00T MultiEmbodimentActionEncoder).

    Lifts the noisy action trajectory into DiT hidden space while injecting
    the discretized flow timestep τ via sinusoidal embedding — giving every
    action token direct awareness of τ in addition to the AdaLayerNorm path.

    Architecture (mirrors GR00T W1 / tau_emb / W2-swish / W3):
        a_emb   = W1(actions)                           [B, T, D_dit]
        tau_emb = SinusoidalTimestepEmbedding(τ, T)     [B, T, D_dit]
        x       = W2(cat(a_emb, tau_emb))  → SiLU       [B, T, D_dit]
        out     = W3(x)                                  [B, T, D_dit]

    Args:
        action_dim: Raw (noisy) action dimension.
        hidden_dim: DiT inner dimension (= num_heads × head_dim).
    """

    def __init__(self, action_dim: int, hidden_dim: int):
        super().__init__()
        self.w1 = nn.Linear(action_dim, hidden_dim)
        self.tau_emb = SinusoidalTimestepEmbedding(hidden_dim)
        self.w2 = nn.Linear(2 * hidden_dim, hidden_dim)
        self.w3 = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, actions: torch.Tensor, t_disc: torch.Tensor) -> torch.Tensor:
        """
        Args:
            actions: [B, T_a, action_dim]  noisy action trajectory.
            t_disc:  [B]                   discretized timestep index.
        Returns:
            [B, T_a, hidden_dim]
        """
        # [B, T, D]
        a_emb = self.w1(actions)
        # [B, T, D]  — same τ broadcast over all action steps (GR00T behaviour)
        tau_emb = self.tau_emb(t_disc, actions.shape[1]).to(dtype=a_emb.dtype)
        # [B, T, 2D] → [B, T, D]
        x = F.silu(self.w2(torch.cat([a_emb, tau_emb], dim=-1)))
        return self.w3(x)

# This makes `_prepare_4d_causal_attention_mask` a leaf function in the FX graph.
# It means that the function will not be traced through and simply appear as a node in the graph.
if is_torch_fx_available():
    if not is_torch_greater_or_equal_than_1_13:
        import torch.fx

    _prepare_4d_causal_attention_mask = torch.fx.wrap(_prepare_4d_causal_attention_mask)


logger = logging.get_logger(__name__)

_CONFIG_FOR_DOC = "Emu3Config"


def _get_unpad_data(attention_mask):
    seqlens_in_batch = attention_mask.sum(dim=-1, dtype=torch.int32)
    indices = torch.nonzero(attention_mask.flatten(), as_tuple=False).flatten()
    max_seqlen_in_batch = seqlens_in_batch.max().item()
    cu_seqlens = F.pad(torch.cumsum(seqlens_in_batch, dim=0, dtype=torch.torch.int32), (1, 0))
    return (
        indices,
        cu_seqlens,
        max_seqlen_in_batch,
    )


def _expand_mask(mask: torch.Tensor, dtype: torch.dtype, tgt_len: Optional[int] = None):
    warnings.warn(
        "Calling `transformers.models.emu3.modeling_emu3._prepare_4d_attention_mask` is deprecated and will be removed in v4.37. Use `transformers.modeling_attn_mask_utils._prepare_4d_attention_mask"
    )
    return _prepare_4d_attention_mask(mask=mask, dtype=dtype, tgt_len=tgt_len)


def _make_causal_mask(
    input_ids_shape: torch.Size, dtype: torch.dtype, device: torch.device, past_key_values_length: int = 0
):
    warnings.warn(
        "Calling `transformers.models.emu3.modeling_emu3._make_causal_mask` is deprecated and will be removed in v4.37. Use `transformers.models.emu3.modeling_emu3.AttentionMaskConverter._make_causal_mask"
    )
    return AttentionMaskConverter._make_causal_mask(
        input_ids_shape=input_ids_shape, dtype=dtype, device=device, past_key_values_length=past_key_values_length
    )


class Emu3RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        """
        Emu3RMSNorm is equivalent to T5LayerNorm
        """
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)


ALL_LAYERNORM_LAYERS.append(Emu3RMSNorm)


class Emu3RotaryEmbedding(nn.Module):
    def __init__(self, dim, max_position_embeddings=2048, base=10000, device=None):
        super().__init__()

        self.dim = dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base
        inv_freq = 1.0 / (self.base ** (torch.arange(0, self.dim, 2).float().to(device) / self.dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        # Build here to make `torch.jit.trace` work.
        self._set_cos_sin_cache(
            seq_len=max_position_embeddings, device=self.inv_freq.device, dtype=torch.get_default_dtype()
        )
    
    def _set_cos_sin_cache(self, seq_len, device, dtype):
        self.max_seq_len_cached = seq_len
        # 强制 float32，不依赖 arange(dtype=...)，规避环境污染
        t = torch.arange(self.max_seq_len_cached, device="cpu").float().to(device=device, dtype=torch.float32)
        # inv_freq = self.inv_freq.to(torch.float32).to(device=device)
        inv_freq = 1.0 / (self.base ** (torch.arange(0, self.dim, 2).float().to(device) / self.dim)).to(torch.float32).to(device=device)
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)

        self.register_buffer("cos_cached", emb.cos().to(dtype), persistent=False)
        self.register_buffer("sin_cached", emb.sin().to(dtype), persistent=False)

    # def _set_cos_sin_cache(self, seq_len, device, dtype):
    #     self.max_seq_len_cached = seq_len
    #     t = torch.arange(self.max_seq_len_cached, device=device, dtype=self.inv_freq.dtype)

    #     freqs = torch.outer(t, self.inv_freq)
    #     # Different from paper, but it uses a different permutation in order to obtain the same calculation
    #     emb = torch.cat((freqs, freqs), dim=-1)
    #     self.register_buffer("cos_cached", emb.cos().to(dtype), persistent=False)
    #     self.register_buffer("sin_cached", emb.sin().to(dtype), persistent=False)

    def forward(self, x, seq_len=None):
        # x: [bs, num_attention_heads, seq_len, head_size]
        if seq_len > self.max_seq_len_cached:
            self._set_cos_sin_cache(seq_len=seq_len, device=x.device, dtype=x.dtype)

        return (
            self.cos_cached[:seq_len].to(dtype=x.dtype),
            self.sin_cached[:seq_len].to(dtype=x.dtype),
        )


class Emu3LinearScalingRotaryEmbedding(Emu3RotaryEmbedding):
    """Emu3RotaryEmbedding extended with linear scaling. Credits to the Reddit user /u/kaiokendev"""

    def __init__(self, dim, max_position_embeddings=2048, base=10000, device=None, scaling_factor=1.0):
        self.scaling_factor = scaling_factor
        super().__init__(dim, max_position_embeddings, base, device)

    def _set_cos_sin_cache(self, seq_len, device, dtype):
        self.max_seq_len_cached = seq_len
        t = torch.arange(self.max_seq_len_cached, device=device, dtype=self.inv_freq.dtype)
        t = t / self.scaling_factor

        freqs = torch.outer(t, self.inv_freq)
        # Different from paper, but it uses a different permutation in order to obtain the same calculation
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos().to(dtype), persistent=False)
        self.register_buffer("sin_cached", emb.sin().to(dtype), persistent=False)


class Emu3DynamicNTKScalingRotaryEmbedding(Emu3RotaryEmbedding):
    """Emu3RotaryEmbedding extended with Dynamic NTK scaling. Credits to the Reddit users /u/bloc97 and /u/emozilla"""

    def __init__(self, dim, max_position_embeddings=2048, base=10000, device=None, scaling_factor=1.0):
        self.scaling_factor = scaling_factor
        super().__init__(dim, max_position_embeddings, base, device)

    def _set_cos_sin_cache(self, seq_len, device, dtype):
        self.max_seq_len_cached = seq_len

        if seq_len > self.max_position_embeddings:
            base = self.base * (
                (self.scaling_factor * seq_len / self.max_position_embeddings) - (self.scaling_factor - 1)
            ) ** (self.dim / (self.dim - 2))
            inv_freq = 1.0 / (base ** (torch.arange(0, self.dim, 2).float().to(device) / self.dim))
            self.register_buffer("inv_freq", inv_freq, persistent=False)

        t = torch.arange(self.max_seq_len_cached, device=device, dtype=self.inv_freq.dtype)

        freqs = torch.outer(t, self.inv_freq)
        # Different from paper, but it uses a different permutation in order to obtain the same calculation
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos().to(dtype), persistent=False)
        self.register_buffer("sin_cached", emb.sin().to(dtype), persistent=False)


def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin, position_ids, unsqueeze_dim=1):
    """Applies Rotary Position Embedding to the query and key tensors.

    Args:
        q (`torch.Tensor`): The query tensor.
        k (`torch.Tensor`): The key tensor.
        cos (`torch.Tensor`): The cosine part of the rotary embedding.
        sin (`torch.Tensor`): The sine part of the rotary embedding.
        position_ids (`torch.Tensor`):
            The position indices of the tokens corresponding to the query and key tensors. For example, this can be
            used to pass offsetted position ids when working with a KV-cache.
        unsqueeze_dim (`int`, *optional*, defaults to 1):
            The 'unsqueeze_dim' argument specifies the dimension along which to unsqueeze cos[position_ids] and
            sin[position_ids] so that they can be properly broadcasted to the dimensions of q and k. For example, note
            that cos[position_ids] and sin[position_ids] have the shape [batch_size, seq_len, head_dim]. Then, if q and
            k have the shape [batch_size, heads, seq_len, head_dim], then setting unsqueeze_dim=1 makes
            cos[position_ids] and sin[position_ids] broadcastable to the shapes of q and k. Similarly, if q and k have
            the shape [batch_size, seq_len, heads, head_dim], then set unsqueeze_dim=2.
    Returns:
        `tuple(torch.Tensor)` comprising of the query and key tensors rotated using the Rotary Position Embedding.
    """
    cos = cos[position_ids].unsqueeze(unsqueeze_dim)
    sin = sin[position_ids].unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


class Emu3MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        if self.config.pretraining_tp > 1:
            slice = self.intermediate_size // self.config.pretraining_tp
            gate_proj_slices = self.gate_proj.weight.split(slice, dim=0)
            up_proj_slices = self.up_proj.weight.split(slice, dim=0)
            down_proj_slices = self.down_proj.weight.split(slice, dim=1)

            gate_proj = torch.cat(
                [F.linear(x, gate_proj_slices[i]) for i in range(self.config.pretraining_tp)], dim=-1
            )
            up_proj = torch.cat([F.linear(x, up_proj_slices[i]) for i in range(self.config.pretraining_tp)], dim=-1)

            intermediate_states = (self.act_fn(gate_proj) * up_proj).split(slice, dim=2)
            down_proj = [
                F.linear(intermediate_states[i], down_proj_slices[i]) for i in range(self.config.pretraining_tp)
            ]
            down_proj = sum(down_proj)
        else:
            down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

        return down_proj


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    This is the equivalent of torch.repeat_interleave(x, dim=1, repeats=n_rep). The hidden states go from (batch,
    num_key_value_heads, seqlen, head_dim) to (batch, num_attention_heads, seqlen, head_dim)
    """
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


class Emu3Attention(nn.Module):
    """Multi-headed attention from 'Attention Is All You Need' paper"""

    def __init__(self, config: Emu3Config, layer_idx: Optional[int] = None):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        if layer_idx is None:
            logger.warning_once(
                f"Instantiating {self.__class__.__name__} without passing `layer_idx` is not recommended and will "
                "to errors during the forward call, if caching is used. Please make sure to provide a `layer_idx` "
                "when creating this class."
            )

        self.attention_dropout = config.attention_dropout
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.hidden_size // self.num_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.max_position_embeddings = config.max_position_embeddings
        self.rope_theta = config.rope_theta
        self.is_causal = True

        if (self.head_dim * self.num_heads) != self.hidden_size:
            raise ValueError(
                f"hidden_size must be divisible by num_heads (got `hidden_size`: {self.hidden_size}"
                f" and `num_heads`: {self.num_heads})."
            )

        # modify here
        # self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)
        # self.k_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        # self.v_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=config.qkv_bias)
        self.k_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=config.qkv_bias)
        self.v_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=config.qkv_bias)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)
        self._init_rope()

    def _init_rope(self):
        if self.config.rope_scaling is None:
            self.rotary_emb = Emu3RotaryEmbedding(
                self.head_dim,
                max_position_embeddings=self.max_position_embeddings,
                base=self.rope_theta,
            )
        else:
            scaling_type = self.config.rope_scaling["type"]
            scaling_factor = self.config.rope_scaling["factor"]
            if scaling_type == "linear":
                self.rotary_emb = Emu3LinearScalingRotaryEmbedding(
                    self.head_dim,
                    max_position_embeddings=self.max_position_embeddings,
                    scaling_factor=scaling_factor,
                    base=self.rope_theta,
                )
            elif scaling_type == "dynamic":
                self.rotary_emb = Emu3DynamicNTKScalingRotaryEmbedding(
                    self.head_dim,
                    max_position_embeddings=self.max_position_embeddings,
                    scaling_factor=scaling_factor,
                    base=self.rope_theta,
                )
            else:
                raise ValueError(f"Unknown RoPE scaling type {scaling_type}")

    def _shape(self, tensor: torch.Tensor, seq_len: int, bsz: int):
        return tensor.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2).contiguous()

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Cache] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        **kwargs,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        if "padding_mask" in kwargs:
            warnings.warn(
                "Passing `padding_mask` is deprecated and will be removed in v4.37. Please make sure use `attention_mask` instead.`"
            )

        bsz, q_len, _ = hidden_states.size()

        if self.config.pretraining_tp > 1:
            key_value_slicing = (self.num_key_value_heads * self.head_dim) // self.config.pretraining_tp
            query_slices = self.q_proj.weight.split(
                (self.num_heads * self.head_dim) // self.config.pretraining_tp, dim=0
            )
            key_slices = self.k_proj.weight.split(key_value_slicing, dim=0)
            value_slices = self.v_proj.weight.split(key_value_slicing, dim=0)

            query_states = [F.linear(hidden_states, query_slices[i]) for i in range(self.config.pretraining_tp)]
            query_states = torch.cat(query_states, dim=-1)

            key_states = [F.linear(hidden_states, key_slices[i]) for i in range(self.config.pretraining_tp)]
            key_states = torch.cat(key_states, dim=-1)

            value_states = [F.linear(hidden_states, value_slices[i]) for i in range(self.config.pretraining_tp)]
            value_states = torch.cat(value_states, dim=-1)

        else:
            query_states = self.q_proj(hidden_states)
            key_states = self.k_proj(hidden_states)
            value_states = self.v_proj(hidden_states)

        query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        kv_seq_len = key_states.shape[-2]
        if past_key_value is not None:
            if self.layer_idx is None:
                raise ValueError(
                    f"The cache structure has changed since version v4.36. If you are using {self.__class__.__name__} "
                    "for auto-regressive decoding with k/v caching, please make sure to initialize the attention class "
                    "with a layer index."
                )
            kv_seq_len += past_key_value.get_usable_length(kv_seq_len, self.layer_idx)
        cos, sin = self.rotary_emb(value_states, seq_len=kv_seq_len)
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, position_ids)

        if past_key_value is not None:
            cache_kwargs = {"sin": sin, "cos": cos}  # Specific to RoPE models
            key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)

        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)

        attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(self.head_dim)

        if attn_weights.size() != (bsz, self.num_heads, q_len, kv_seq_len):
            raise ValueError(
                f"Attention weights should be of size {(bsz, self.num_heads, q_len, kv_seq_len)}, but is"
                f" {attn_weights.size()}"
            )

        if attention_mask is not None:
            if attention_mask.size() != (bsz, 1, q_len, kv_seq_len):
                raise ValueError(
                    f"Attention mask should be of size {(bsz, 1, q_len, kv_seq_len)}, but is {attention_mask.size()}"
                )
            attn_weights = attn_weights + attention_mask

        # upcast attention to fp32
        attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
        attn_weights = nn.functional.dropout(attn_weights, p=self.attention_dropout, training=self.training)
        attn_output = torch.matmul(attn_weights, value_states)

        if attn_output.size() != (bsz, self.num_heads, q_len, self.head_dim):
            raise ValueError(
                f"`attn_output` should be of size {(bsz, self.num_heads, q_len, self.head_dim)}, but is"
                f" {attn_output.size()}"
            )

        attn_output = attn_output.transpose(1, 2).contiguous()

        attn_output = attn_output.reshape(bsz, q_len, self.hidden_size)

        if self.config.pretraining_tp > 1:
            attn_output = attn_output.split(self.hidden_size // self.config.pretraining_tp, dim=2)
            o_proj_slices = self.o_proj.weight.split(self.hidden_size // self.config.pretraining_tp, dim=1)
            attn_output = sum([F.linear(attn_output[i], o_proj_slices[i]) for i in range(self.config.pretraining_tp)])
        else:
            attn_output = self.o_proj(attn_output)

        if not output_attentions:
            attn_weights = None

        return attn_output, attn_weights, past_key_value


class Emu3FlashAttention2(Emu3Attention):
    """
    Emu3 flash attention module. This module inherits from `Emu3Attention` as the weights of the module stays
    untouched. The only required change would be on the forward pass where it needs to correctly call the public API of
    flash attention and deal with padding tokens in case the input contains any of them.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # TODO: Should be removed once Flash Attention for RoCm is bumped to 2.1.
        # flash_attn<2.1 generates top-left aligned causal mask, while what is needed here is bottom-right alignement, that was made default for flash_attn>=2.1. This attribute is used to handle this difference. Reference: https://github.com/Dao-AILab/flash-attention/releases/tag/v2.1.0.
        # Beware that with flash_attn<2.1, using q_seqlen != k_seqlen (except for the case q_seqlen == 1) produces a wrong mask (top-left).
        self._flash_attn_uses_top_left_mask = not is_flash_attn_greater_or_equal_2_10()

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.LongTensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Cache] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        **kwargs,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        # Emu3FlashAttention2 attention does not support output_attentions
        if "padding_mask" in kwargs:
            warnings.warn(
                "Passing `padding_mask` is deprecated and will be removed in v4.37. Please make sure use `attention_mask` instead.`"
            )

            # overwrite attention_mask with padding_mask
            attention_mask = kwargs.pop("padding_mask")

        output_attentions = False

        bsz, q_len, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        # Flash attention requires the input to have the shape
        # batch_size x seq_length x head_dim x hidden_dim
        # therefore we just need to keep the original shape
        query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        kv_seq_len = key_states.shape[-2]
        if past_key_value is not None:
            kv_seq_len += past_key_value.get_usable_length(kv_seq_len, self.layer_idx)

        cos, sin = self.rotary_emb(value_states, seq_len=kv_seq_len)
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, position_ids)

        if past_key_value is not None:
            cache_kwargs = {"sin": sin, "cos": cos}  # Specific to RoPE models
            key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)

        # TODO: These transpose are quite inefficient but Flash Attention requires the layout [batch_size, sequence_length, num_heads, head_dim]. We would need to refactor the KV cache
        # to be able to avoid many of these transpose/reshape/view.
        query_states = query_states.transpose(1, 2)
        key_states = key_states.transpose(1, 2)
        value_states = value_states.transpose(1, 2)

        dropout_rate = self.attention_dropout if self.training else 0.0

        # In PEFT, usually we cast the layer norms in float32 for training stability reasons
        # therefore the input hidden states gets silently casted in float32. Hence, we need
        # cast them back in the correct dtype just to be sure everything works as expected.
        # This might slowdown training & inference so it is recommended to not cast the LayerNorms
        # in fp32. (Emu3RMSNorm handles it correctly)

        input_dtype = query_states.dtype
        if input_dtype == torch.float32:
            # Handle the case where the model is quantized
            if hasattr(self.config, "_pre_quantization_dtype"):
                target_dtype = self.config._pre_quantization_dtype
            else:
                target_dtype = self.q_proj.weight.dtype

            logger.warning_once(
                f"The input hidden states seems to be silently casted in float32, this might be related to"
                f" the fact you have upcasted embedding or layer norm layers in float32. We will cast back the input in"
                f" {target_dtype}."
            )

            query_states = query_states.to(target_dtype)
            key_states = key_states.to(target_dtype)
            value_states = value_states.to(target_dtype)

        attn_output = self._flash_attention_forward(
            query_states, key_states, value_states, attention_mask, q_len, dropout=dropout_rate
        )

        attn_output = attn_output.reshape(bsz, q_len, self.hidden_size).contiguous()
        attn_output = self.o_proj(attn_output)

        if not output_attentions:
            attn_weights = None

        return attn_output, attn_weights, past_key_value

    def _flash_attention_forward(
        self, query_states, key_states, value_states, attention_mask, query_length, dropout=0.0, softmax_scale=None
    ):
        """
        Calls the forward method of Flash Attention - if the input hidden states contain at least one padding token
        first unpad the input, then computes the attention scores and pad the final attention scores.

        Args:
            query_states (`torch.Tensor`):
                Input query states to be passed to Flash Attention API
            key_states (`torch.Tensor`):
                Input key states to be passed to Flash Attention API
            value_states (`torch.Tensor`):
                Input value states to be passed to Flash Attention API
            attention_mask (`torch.Tensor`):
                The padding mask - corresponds to a tensor of size `(batch_size, seq_len)` where 0 stands for the
                position of padding tokens and 1 for the position of non-padding tokens.
            dropout (`int`, *optional*):
                Attention dropout
            softmax_scale (`float`, *optional*):
                The scaling of QK^T before applying softmax. Default to 1 / sqrt(head_dim)
        """
        if not self._flash_attn_uses_top_left_mask:
            causal = self.is_causal
        else:
            # TODO: Remove the `query_length != 1` check once Flash Attention for RoCm is bumped to 2.1. For details, please see the comment in Emu3FlashAttention2 __init__.
            causal = self.is_causal and query_length != 1

        # Contains at least one padding token in the sequence
        if attention_mask is not None:
            batch_size = query_states.shape[0]
            query_states, key_states, value_states, indices_q, cu_seq_lens, max_seq_lens = self._upad_input(
                query_states, key_states, value_states, attention_mask, query_length
            )

            cu_seqlens_q, cu_seqlens_k = cu_seq_lens
            max_seqlen_in_batch_q, max_seqlen_in_batch_k = max_seq_lens

            attn_output_unpad = flash_attn_varlen_func(
                query_states,
                key_states,
                value_states,
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_k=cu_seqlens_k,
                max_seqlen_q=max_seqlen_in_batch_q,
                max_seqlen_k=max_seqlen_in_batch_k,
                dropout_p=dropout,
                softmax_scale=softmax_scale,
                causal=causal,
            )

            attn_output = pad_input(attn_output_unpad, indices_q, batch_size, query_length)
        else:
            attn_output = flash_attn_func(
                query_states, key_states, value_states, dropout, softmax_scale=softmax_scale, causal=causal
            )

        return attn_output

    def _upad_input(self, query_layer, key_layer, value_layer, attention_mask, query_length):
        indices_k, cu_seqlens_k, max_seqlen_in_batch_k = _get_unpad_data(attention_mask)
        batch_size, kv_seq_len, num_key_value_heads, head_dim = key_layer.shape

        key_layer = index_first_axis(
            key_layer.reshape(batch_size * kv_seq_len, num_key_value_heads, head_dim), indices_k
        )
        value_layer = index_first_axis(
            value_layer.reshape(batch_size * kv_seq_len, num_key_value_heads, head_dim), indices_k
        )
        if query_length == kv_seq_len:
            query_layer = index_first_axis(
                query_layer.reshape(batch_size * kv_seq_len, self.num_heads, head_dim), indices_k
            )
            cu_seqlens_q = cu_seqlens_k
            max_seqlen_in_batch_q = max_seqlen_in_batch_k
            indices_q = indices_k
        elif query_length == 1:
            max_seqlen_in_batch_q = 1
            cu_seqlens_q = torch.arange(
                batch_size + 1, dtype=torch.int32, device=query_layer.device
            )  # There is a memcpy here, that is very bad.
            indices_q = cu_seqlens_q[:-1]
            query_layer = query_layer.squeeze(1)
        else:
            # The -q_len: slice assumes left padding.
            attention_mask = attention_mask[:, -query_length:]
            query_layer, indices_q, cu_seqlens_q, max_seqlen_in_batch_q = unpad_input(query_layer, attention_mask)

        return (
            query_layer,
            key_layer,
            value_layer,
            indices_q,
            (cu_seqlens_q, cu_seqlens_k),
            (max_seqlen_in_batch_q, max_seqlen_in_batch_k),
        )


class Emu3SdpaAttention(Emu3Attention):
    """
    Emu3 attention module using torch.nn.functional.scaled_dot_product_attention. This module inherits from
    `Emu3Attention` as the weights of the module stays untouched. The only changes are on the forward pass to adapt to
    SDPA API.
    """

    # Adapted from Emu3Attention.forward
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Cache] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        if output_attentions:
            # TODO: Improve this warning with e.g. `model.config.attn_implementation = "manual"` once this is implemented.
            logger.warning_once(
                "Emu3Model is using Emu3SdpaAttention, but `torch.nn.functional.scaled_dot_product_attention` does not support `output_attentions=True`. Falling back to the manual attention implementation, "
                'but specifying the manual implementation will be required from Transformers version v5.0.0 onwards. This warning can be removed using the argument `attn_implementation="eager"` when loading the model.'
            )
            return super().forward(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_value=past_key_value,
                output_attentions=output_attentions,
                use_cache=use_cache,
            )

        bsz, q_len, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        kv_seq_len = key_states.shape[-2]
        if past_key_value is not None:
            kv_seq_len += past_key_value.get_usable_length(kv_seq_len, self.layer_idx)
        cos, sin = self.rotary_emb(value_states, seq_len=kv_seq_len)

        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, position_ids)

        if past_key_value is not None:
            cache_kwargs = {"sin": sin, "cos": cos}  # Specific to RoPE models
            key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)

        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)

        if attention_mask is not None:
            if attention_mask.size() != (bsz, 1, q_len, kv_seq_len):
                raise ValueError(
                    f"Attention mask should be of size {(bsz, 1, q_len, kv_seq_len)}, but is {attention_mask.size()}"
                )

        # SDPA with memory-efficient backend is currently (torch==2.1.2) bugged with non-contiguous inputs with custom attn_mask,
        # Reference: https://github.com/pytorch/pytorch/issues/112577.
        if query_states.device.type == "cuda" and attention_mask is not None:
            query_states = query_states.contiguous()
            key_states = key_states.contiguous()
            value_states = value_states.contiguous()

        attn_output = torch.nn.functional.scaled_dot_product_attention(
            query_states,
            key_states,
            value_states,
            attn_mask=attention_mask,
            dropout_p=self.attention_dropout if self.training else 0.0,
            # The q_len > 1 is necessary to match with AttentionMaskConverter.to_causal_4d that does not create a causal mask in case q_len == 1.
            is_causal=self.is_causal and attention_mask is None and q_len > 1,
        )

        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(bsz, q_len, self.hidden_size)

        attn_output = self.o_proj(attn_output)

        return attn_output, None, past_key_value


EMU3_ATTENTION_CLASSES = {
    "eager": Emu3Attention,
    "flash_attention_2": Emu3FlashAttention2,
    "sdpa": Emu3SdpaAttention,
}


class Emu3DecoderLayer(nn.Module):
    def __init__(self, config: Emu3Config, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.dropout = nn.Dropout(config.attention_dropout)
        
        # Attention Logging Mixed Attention initialization
        attn_implementation = config._attn_implementation
        if getattr(config, "enable_attn_logging", False) and layer_idx == config.num_hidden_layers - 1:
            attn_implementation = "eager"
            
        self.self_attn = EMU3_ATTENTION_CLASSES[attn_implementation](config=config, layer_idx=layer_idx)

        self.mlp = Emu3MLP(config)
        self.input_layernorm = Emu3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Emu3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor]] = None,
        output_attentions: Optional[bool] = False,
        use_cache: Optional[bool] = False,
        **kwargs,
    ) -> Tuple[torch.FloatTensor, Optional[Tuple[torch.FloatTensor, torch.FloatTensor]]]:
        """
        Args:
            hidden_states (`torch.FloatTensor`): input to the layer of shape `(batch, seq_len, embed_dim)`
            attention_mask (`torch.FloatTensor`, *optional*):
                attention mask of size `(batch_size, sequence_length)` if flash attention is used or `(batch_size, 1,
                query_sequence_length, key_sequence_length)` if default attention is used.
            output_attentions (`bool`, *optional*):
                Whether or not to return the attentions tensors of all attention layers. See `attentions` under
                returned tensors for more detail.
            use_cache (`bool`, *optional*):
                If set to `True`, `past_key_values` key value states are returned and can be used to speed up decoding
                (see `past_key_values`).
            past_key_value (`Tuple(torch.FloatTensor)`, *optional*): cached past key and value projection states
        """
        if "padding_mask" in kwargs:
            warnings.warn(
                "Passing `padding_mask` is deprecated and will be removed in v4.37. Please make sure use `attention_mask` instead.`"
            )

        residual = hidden_states

        hidden_states = self.input_layernorm(hidden_states)

        # Self Attention
        hidden_states, self_attn_weights, present_key_value = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            output_attentions=output_attentions,
            use_cache=use_cache,
            **kwargs,
        )
        hidden_states = residual + self.dropout(hidden_states)

        # Fully Connected
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + self.dropout(hidden_states)

        outputs = (hidden_states,)

        if output_attentions:
            outputs += (self_attn_weights,)

        if use_cache:
            outputs += (present_key_value,)

        return outputs


EMU3_START_DOCSTRING = r"""
    This model inherits from [`PreTrainedModel`]. Check the superclass documentation for the generic methods the
    library implements for all its model (such as downloading or saving, resizing the input embeddings, pruning heads
    etc.)

    This model is also a PyTorch [torch.nn.Module](https://pytorch.org/docs/stable/nn.html#torch.nn.Module) subclass.
    Use it as a regular PyTorch Module and refer to the PyTorch documentation for all matter related to general usage
    and behavior.

    Parameters:
        config ([`Emu3Config`]):
            Model configuration class with all the parameters of the model. Initializing with a config file does not
            load the weights associated with the model, only the configuration. Check out the
            [`~PreTrainedModel.from_pretrained`] method to load the model weights.
"""


@add_start_docstrings(
    "The bare Emu3 Model outputting raw hidden-states without any specific head on top.",
    EMU3_START_DOCSTRING,
)
class Emu3PreTrainedModel(PreTrainedModel):
    config_class = Emu3Config
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["Emu3DecoderLayer"]
    _skip_keys_device_placement = "past_key_values"
    _supports_flash_attn_2 = True
    _supports_sdpa = True
    _supports_cache_class = True

    def _init_weights(self, module):
        std = self.config.initializer_range
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()


EMU3_INPUTS_DOCSTRING = r"""
    Args:
        input_ids (`torch.LongTensor` of shape `(batch_size, sequence_length)`):
            Indices of input sequence tokens in the vocabulary. Padding will be ignored by default should you provide
            it.

            Indices can be obtained using [`AutoTokenizer`]. See [`PreTrainedTokenizer.encode`] and
            [`PreTrainedTokenizer.__call__`] for details.

            [What are input IDs?](../glossary#input-ids)
        attention_mask (`torch.Tensor` of shape `(batch_size, sequence_length)`, *optional*):
            Mask to avoid performing attention on padding token indices. Mask values selected in `[0, 1]`:

            - 1 for tokens that are **not masked**,
            - 0 for tokens that are **masked**.

            [What are attention masks?](../glossary#attention-mask)

            Indices can be obtained using [`AutoTokenizer`]. See [`PreTrainedTokenizer.encode`] and
            [`PreTrainedTokenizer.__call__`] for details.

            If `past_key_values` is used, optionally only the last `input_ids` have to be input (see
            `past_key_values`).

            If you want to change padding behavior, you should read [`modeling_opt._prepare_decoder_attention_mask`]
            and modify to your needs. See diagram 1 in [the paper](https://arxiv.org/abs/1910.13461) for more
            information on the default strategy.

            - 1 indicates the head is **not masked**,
            - 0 indicates the head is **masked**.
        position_ids (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
            Indices of positions of each input sequence tokens in the position embeddings. Selected in the range `[0,
            config.n_positions - 1]`.

            [What are position IDs?](../glossary#position-ids)
        past_key_values (`Cache` or `tuple(tuple(torch.FloatTensor))`, *optional*):
            Pre-computed hidden-states (key and values in the self-attention blocks and in the cross-attention
            blocks) that can be used to speed up sequential decoding. This typically consists in the `past_key_values`
            returned by the model at a previous stage of decoding, when `use_cache=True` or `config.use_cache=True`.

            Two formats are allowed:
            - a [`~cache_utils.Cache`] instance;
            - Tuple of `tuple(torch.FloatTensor)` of length `config.n_layers`, with each tuple having 2 tensors of
            shape `(batch_size, num_heads, sequence_length, embed_size_per_head)`). This is also known as the legacy
            cache format.

            The model will output the same cache format that is fed as input. If no `past_key_values` are passed, the
            legacy cache format will be returned.

            If `past_key_values` are used, the user can optionally input only the last `input_ids` (those that don't
            have their past key value states given to this model) of shape `(batch_size, 1)` instead of all `input_ids`
            of shape `(batch_size, sequence_length)`.
        inputs_embeds (`torch.FloatTensor` of shape `(batch_size, sequence_length, hidden_size)`, *optional*):
            Optionally, instead of passing `input_ids` you can choose to directly pass an embedded representation. This
            is useful if you want more control over how to convert `input_ids` indices into associated vectors than the
            model's internal embedding lookup matrix.
        use_cache (`bool`, *optional*):
            If set to `True`, `past_key_values` key value states are returned and can be used to speed up decoding (see
            `past_key_values`).
        output_attentions (`bool`, *optional*):
            Whether or not to return the attentions tensors of all attention layers. See `attentions` under returned
            tensors for more detail.
        output_hidden_states (`bool`, *optional*):
            Whether or not to return the hidden states of all layers. See `hidden_states` under returned tensors for
            more detail.
        return_dict (`bool`, *optional*):
            Whether or not to return a [`~utils.ModelOutput`] instead of a plain tuple.
"""


@add_start_docstrings(
    "The bare Emu3 Model outputting raw hidden-states without any specific head on top.",
    EMU3_START_DOCSTRING,
)
class Emu3Model(Emu3PreTrainedModel):
    """
    Transformer decoder consisting of *config.num_hidden_layers* layers. Each layer is a [`Emu3DecoderLayer`]

    Args:
        config: Emu3Config
    """

    def __init__(self, config: Emu3Config):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.dropout = nn.Dropout(config.attention_dropout)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            [Emu3DecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self._use_sdpa = config._attn_implementation == "sdpa"
        self._use_flash_attention_2 = config._attn_implementation == "flash_attention_2"
        self.norm = Emu3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        self.gradient_checkpointing = False
        # Initialize weights and apply final processing
        self.post_init()

    def get_input_embeddings(self):
        return self.embed_tokens

    def set_input_embeddings(self, value):
        self.embed_tokens = value

    @add_start_docstrings_to_model_forward(EMU3_INPUTS_DOCSTRING)
    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ) -> Union[Tuple, BaseModelOutputWithPast]:
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        use_cache = use_cache if use_cache is not None else self.config.use_cache

        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        # retrieve input_ids and inputs_embeds
        if input_ids is not None and inputs_embeds is not None:
            raise ValueError("You cannot specify both input_ids and inputs_embeds at the same time")
        elif input_ids is not None:
            batch_size, seq_length = input_ids.shape[:2]
        elif inputs_embeds is not None:
            batch_size, seq_length = inputs_embeds.shape[:2]
        else:
            raise ValueError("You have to specify either input_ids or inputs_embeds")

        if self.gradient_checkpointing and self.training:
            if use_cache:
                logger.warning_once(
                    "`use_cache=True` is incompatible with gradient checkpointing. Setting `use_cache=False`..."
                )
                use_cache = False

        past_key_values_length = 0
        if use_cache:
            use_legacy_cache = not isinstance(past_key_values, Cache)
            if use_legacy_cache:
                past_key_values = DynamicCache.from_legacy_cache(past_key_values)
            past_key_values_length = past_key_values.get_usable_length(seq_length)

        if position_ids is None:
            device = input_ids.device if input_ids is not None else inputs_embeds.device
            position_ids = torch.arange(
                past_key_values_length, seq_length + past_key_values_length, dtype=torch.long, device=device
            )
            position_ids = position_ids.unsqueeze(0)

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        has_attn_logging = getattr(self.config, "enable_attn_logging", False)
        attention_mask_2d = None
        attention_mask_4d = None

        if self._use_flash_attention_2:
            # 2d mask is passed through the layers
            attention_mask_2d = attention_mask if (attention_mask is not None and 0 in attention_mask) else None
            # If we have attention logging, we also need a 4d mask for the final eager layer
            if has_attn_logging:
                attention_mask_4d = _prepare_4d_causal_attention_mask(
                    attention_mask, (batch_size, seq_length), inputs_embeds, past_key_values_length
                )
        elif self._use_sdpa and not output_attentions:
            # output_attentions=True can not be supported when using SDPA, and we fall back on
            # the manual implementation that requires a 4D causal mask in all cases.
            attention_mask_4d = _prepare_4d_causal_attention_mask_for_sdpa(
                attention_mask,
                (batch_size, seq_length),
                inputs_embeds,
                past_key_values_length,
            )
        else:
            # 4d mask is passed through the layers
            attention_mask_4d = _prepare_4d_causal_attention_mask(
                attention_mask, (batch_size, seq_length), inputs_embeds, past_key_values_length
            )

        # embed positions
        hidden_states = self.dropout(inputs_embeds)

        # decoder layers
        all_hidden_states = () if output_hidden_states else None
        all_self_attns = () if output_attentions else None
        next_decoder_cache = None

        for i, decoder_layer in enumerate(self.layers):
            if output_hidden_states:
                all_hidden_states += (hidden_states,)

            # Select mask for this layer
            if isinstance(decoder_layer.self_attn, Emu3FlashAttention2):
                current_attention_mask = attention_mask_2d
            else:
                current_attention_mask = attention_mask_4d

            if self.gradient_checkpointing and self.training:
                layer_outputs = self._gradient_checkpointing_func(
                    decoder_layer.__call__,
                    hidden_states,
                    current_attention_mask,
                    position_ids,
                    past_key_values,
                    output_attentions,
                    use_cache,
                )
            else:
                layer_outputs = decoder_layer(
                    hidden_states,
                    attention_mask=current_attention_mask,
                    position_ids=position_ids,
                    past_key_value=past_key_values,
                    output_attentions=output_attentions,
                    use_cache=use_cache,
                )

            hidden_states = layer_outputs[0]

            if use_cache:
                next_decoder_cache = layer_outputs[2 if output_attentions else 1]

            if output_attentions:
                all_self_attns += (layer_outputs[1],)

        hidden_states = self.norm(hidden_states)

        # add hidden states from the last decoder layer
        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        next_cache = None
        if use_cache:
            next_cache = next_decoder_cache.to_legacy_cache() if use_legacy_cache else next_decoder_cache
        if not return_dict:
            return tuple(v for v in [hidden_states, next_cache, all_hidden_states, all_self_attns] if v is not None)
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=next_cache,
            hidden_states=all_hidden_states,
            attentions=all_self_attns,
        )


class Emu3ForCausalLM(Emu3PreTrainedModel):
    _tied_weights_keys = ["lm_head.weight"]

    def __init__(self, config):
        super().__init__(config)
        self.model = Emu3Model(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # Initialize weights and apply final processing
        self.post_init()

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def set_input_embeddings(self, value):
        self.model.embed_tokens = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def set_decoder(self, decoder):
        self.model = decoder

    def get_decoder(self):
        return self.model

    @add_start_docstrings_to_model_forward(EMU3_INPUTS_DOCSTRING)
    @replace_return_docstrings(output_type=CausalLMOutputWithPast, config_class=_CONFIG_FOR_DOC)
    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        r"""
        Args:
            labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
                Labels for computing the masked language modeling loss. Indices should either be in `[0, ...,
                config.vocab_size]` or -100 (see `input_ids` docstring). Tokens with indices set to `-100` are ignored
                (masked), the loss is only computed for the tokens with labels in `[0, ..., config.vocab_size]`.

        Returns:

        Example:

        ```python
        >>> from transformers import AutoTokenizer, AutoModel, AutoImageProcessor, AutoModelForCausalLM
        >>> from transformers.generation.configuration_utils import GenerationConfig
        >>> from transformers.generation import LogitsProcessorList, PrefixConstrainedLogitsProcessor, UnbatchedClassifierFreeGuidanceLogitsProcessor
        >>> from transformers import Emu3Processor
        >>> from PIL import Image

        >>> model = AutoModelForCausalLM.from_pretrained(PATH_TO_CONVERTED_EMU3_WEIGHTS)
        >>> tokenizer = AutoTokenizer.from_pretrained(PATH_TO_CONVERTED_TOKENIZER)
        >>> image_processor = AutoImageProcessor.from_pretrained(PATH_TO_CONVERTED_IMAGE_PROCESSER)
        >>> image_tokenizer = AutoModel.from_pretrained(PATH_TO_CONVERTED_TOKENIZER_WEIGHTS).eval()
        >>> processor = Emu3Processor(image_processor, image_tokenizer, tokenizer)

        >>> # Generation
        >>> prompt = "An Emu in cartoon style, it is wearing sunglasses."

        >>> pos_inputs = processor(text=prompt, mode='G', ratio="4:3", image_area=model.config.image_area, return_tensors="pt")
        >>> neg_inputs = processor(text="", mode='G', ratio="4:3", image_area=model.config.image_area, return_tensors="pt")

        >>> GENERATION_CONFIG = GenerationConfig(
        >>>     use_cache=True,
        >>>     eos_token_id=model.config.eos_token_id,
        >>>     pad_token_id=model.config.pad_token_id,
        >>>     max_new_tokens=40960,
        >>>     do_sample=True,
        >>>     top_k=2048,
        >>> )

        >>> h, w = pos_inputs.image_size[0]
        >>> constrained_fn = processor.build_prefix_constrained_fn(h, w)
        >>> logits_processor = LogitsProcessorList([
        >>>     UnbatchedClassifierFreeGuidanceLogitsProcessor(
        >>>         classifier_free_guidance, 
        >>>         model,
        >>>         unconditional_ids=neg_inputs.input_ids.to("cuda:0"),
        >>>     ),
        >>>     PrefixConstrainedLogitsProcessor(
        >>>         constrained_fn,
        >>>         num_beams=1,
        >>>     ),
        >>> ])

        >>> outputs = model.generate(pos_inputs.input_ids.to("cuda:0"), GENERATION_CONFIG, logits_processor=logits_processor)
        >>> generate_ids = model.generate(inputs.input_ids, max_length=30)
        >>> tokenizer.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        >>> mm_list = processor.decode(outputs[0])

        >>> # Understanding
        >>> prompt = "Provide a one-sentence caption for the provided image."
        >>> image = Image.open(TEST_IMAGE_PATH)

        >>> inputs = processor(text=text, image=image, mode='U', padding_side="left", padding="longest", return_tensors="pt")
        >>> input_ids = inputs.input_ids.to("cuda:0")
        >>> GENERATION_CONFIG = GenerationConfig(
        >>>     pad_token_id=tokenizer.pad_token_id,
        >>>     bos_token_id=tokenizer.bos_token_id,
        >>>     eos_token_id=tokenizer.eos_token_id,
        >>> )

        >>> outputs = model.generate(input_ids, GENERATION_CONFIG, max_new_tokens=100)
        >>> outputs = outputs[:, input_ids.shape[-1]:]
        >>> answer = processor.batch_decode(outputs, skip_special_tokens=True)
        ```"""
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        # decoder outputs consists of (dec_features, layer_state, dec_hidden, dec_attn)
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

        hidden_states = outputs[0]
        if self.config.pretraining_tp > 1:
            lm_head_slices = self.lm_head.weight.split(self.vocab_size // self.config.pretraining_tp, dim=0)
            logits = [F.linear(hidden_states, lm_head_slices[i]) for i in range(self.config.pretraining_tp)]
            logits = torch.cat(logits, dim=-1)
        else:
            logits = self.lm_head(hidden_states)
        logits = logits.float()

        loss = None
        if labels is not None:
            # Shift so that tokens < n predict n
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            # Flatten the tokens
            loss_fct = CrossEntropyLoss()
            shift_logits = shift_logits.view(-1, self.config.vocab_size)
            shift_labels = shift_labels.view(-1)
            # Enable model parallelism
            shift_labels = shift_labels.to(shift_logits.device)
            loss = loss_fct(shift_logits, shift_labels)

        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    def prepare_inputs_for_generation(
        self, input_ids, past_key_values=None, attention_mask=None, inputs_embeds=None, **kwargs
    ):
        if past_key_values is not None:
            if isinstance(past_key_values, Cache):
                cache_length = past_key_values.get_seq_length()
                past_length = past_key_values.seen_tokens
                max_cache_length = past_key_values.get_max_length()
            else:
                cache_length = past_length = past_key_values[0][0].shape[2]
                max_cache_length = None

            # Keep only the unprocessed tokens:
            # 1 - If the length of the attention_mask exceeds the length of input_ids, then we are in a setting where
            # some of the inputs are exclusivelly passed as part of the cache (e.g. when passing input_embeds as
            # input)
            if attention_mask is not None and attention_mask.shape[1] > input_ids.shape[1]:
                input_ids = input_ids[:, -(attention_mask.shape[1] - past_length) :]
            # 2 - If the past_length is smaller than input_ids', then input_ids holds all input tokens. We can discard
            # input_ids based on the past_length.
            elif past_length < input_ids.shape[1]:
                input_ids = input_ids[:, past_length:]
            # 3 - Otherwise (past_length >= input_ids.shape[1]), let's assume input_ids only has unprocessed tokens.

            # If we are about to go beyond the maximum cache length, we need to crop the input attention mask.
            if (
                max_cache_length is not None
                and attention_mask is not None
                and cache_length + input_ids.shape[1] > max_cache_length
            ):
                attention_mask = attention_mask[:, -max_cache_length:]

        position_ids = kwargs.get("position_ids", None)
        if attention_mask is not None and position_ids is None:
            # create position_ids on the fly for batch generation
            position_ids = attention_mask.long().cumsum(-1) - 1
            position_ids.masked_fill_(attention_mask == 0, 1)
            if past_key_values:
                position_ids = position_ids[:, -input_ids.shape[1] :]

        # if `inputs_embeds` are passed, we only want to use them in the 1st generation step
        if inputs_embeds is not None and past_key_values is None:
            model_inputs = {"inputs_embeds": inputs_embeds}
        else:
            model_inputs = {"input_ids": input_ids}

        model_inputs.update(
            {
                "position_ids": position_ids,
                "past_key_values": past_key_values,
                "use_cache": kwargs.get("use_cache"),
                "attention_mask": attention_mask,
            }
        )
        return model_inputs

    @staticmethod
    def _reorder_cache(past_key_values, beam_idx):
        reordered_past = ()
        for layer_past in past_key_values:
            reordered_past += (
                tuple(past_state.index_select(0, beam_idx.to(past_state.device)) for past_state in layer_past),
            )
        return reordered_past


class MAPActionDecoder(nn.Module):
    """MAP-based action decoder (UniVLA style).

    Pools visual token hidden states and action token hidden states via two
    separate MAPBlock attention-pooling layers, then projects to continuous
    actions with a Linear + Tanh head.

    Args:
        hidden_size:   Backbone hidden dim (4096 for Emu3).
        embed_dim:     Internal pooling dim (512 by default).
        action_frames: Number of action frames to predict (T_a).
        action_dim:    Continuous action dimension (14 for dual-arm).
    """

    def __init__(self, hidden_size: int = 4096, embed_dim: int = 512,
                 action_frames: int = 1, action_dim: int = 14):
        super().__init__()
        n_heads = embed_dim // 64
        self.visual_pool = MAPBlock(n_latents=1, vis_dim=hidden_size,
                                    embed_dim=embed_dim, n_heads=n_heads)
        self.action_pool  = MAPBlock(n_latents=1, vis_dim=hidden_size,
                                     embed_dim=embed_dim, n_heads=n_heads)
        self.proj = nn.Sequential(
            nn.Linear(embed_dim, action_frames * action_dim),
            nn.Tanh(),
        )
        self.action_frames = action_frames
        self.action_dim    = action_dim

    def forward(self, action_hs: torch.Tensor,
                visual_hs: torch.Tensor) -> torch.Tensor:
        # action_hs: [B, N_a, H]   visual_hs: [B, N_v, H]
        visual_embed = self.visual_pool(visual_hs)                          # [B, D]
        action_embed = self.action_pool(action_hs, init_embed=visual_embed) # [B, D]
        B = action_hs.shape[0]
        return self.proj(action_embed).reshape(B, self.action_frames, self.action_dim)


class ActionProjector(nn.Module):
    def __init__(self, in_channels, dim):
        super(ActionProjector, self).__init__()
        # Initialize the linear layers W1, W2, W3
        self.W1 = nn.Linear(in_channels, dim)
        self.W2 = nn.Linear(dim + dim, dim)  # Concatenating 2 encodings (dim + dim)
        self.W3 = nn.Linear(dim, dim)
        self.nonlinearity = nn.SiLU()  # swish
        
        # Initialize the weights
        self._initialize_weights()

    def _initialize_weights(self):
        # Use Xavier initialization for the linear layer weights
        nn.init.xavier_uniform_(self.W1.weight)
        nn.init.xavier_uniform_(self.W2.weight)
        nn.init.xavier_uniform_(self.W3.weight)
        
        # Initialize the biases to zeros
        if self.W1.bias is not None:
            nn.init.zeros_(self.W1.bias)
        if self.W2.bias is not None:
            nn.init.zeros_(self.W2.bias)
        if self.W3.bias is not None:
            nn.init.zeros_(self.W3.bias)

    def forward(self, x, tau):
        """
        Forward pass through the ActionProjector.

        Args:
            x (torch.Tensor): Input tensor, shape (batch_size, seq_len, dim)
            tau (torch.Tensor): Timestep tensor, shape (batch_size, seq_len, dim)

        Returns:
            torch.Tensor: Output tensor, shape (batch_size, seq_len, dim)
        """
        # Apply linear transformation W1 to each element in the sequence (along dim=2)
        out1 = self.W1(x)  # Shape: (batch_size, seq_len, dim)

        # Concatenate out1 and tau along the last dimension
        out2 = self.W2(torch.cat([out1, tau], dim=-1))  # Shape: (batch_size, seq_len, dim)

        # Apply linear transformation W3
        out3 = self.W3(self.nonlinearity(out2))  # Shape: (batch_size, seq_len, dim)

        return out3

class FinalLayer(nn.Module):
    def __init__(self, hidden_size, out_channels):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(
            hidden_size, out_channels, bias=True
        )
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True),
        )
        # # init zero
        nn.init.constant_(self.linear.weight, 0)
        nn.init.constant_(self.linear.bias, 0)

    def modulate(self, x, shift, scale):
        return x * (1 + scale) + shift

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=2)
        x = self.modulate(self.norm_final(x), shift, scale)
        x = self.linear(x)
        return x

class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim, theta=10000):
        super().__init__()
        self.dim = dim
        self.theta = theta

    def forward(self, x):
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(self.theta) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb

class Emu3MoE(Emu3PreTrainedModel):
    _tied_weights_keys = ["lm_head.weight"]

    def __init__(self, config):
        super().__init__(config)
        logger.debug("Emu3MoE configuration: %s", config)

        # Base model (the same as in Emu3ForCausalLM)
        self.model = Emu3Model(config)
        self.vocab_size = config.vocab_size

        if hasattr(config, "vision_loss_weight"):
            self.use_weight = True
            self.vision_loss_weight = config.vision_loss_weight
            self.eov_token_id = config.eov_token_id
            self.bov_token_id = config.bov_token_id
        else:
            self.use_weight = False

        if config.action_experts:
            self.action_experts = config.action_experts
            _dit_inner = config.action_dit_num_heads * config.action_dit_head_dim

            # D4: GR00T-aligned ActionEncoder — lifts noisy action into DiT space
            # while injecting sinusoidal τ directly into action token features.
            # Replaces the old single-layer action_input_proj.
            # [B, T_a, action_dim] → [B, T_a, D_dit]
            self.action_encoder = ActionEncoder(config.action_dim, _dit_inner)

            # D9: Learned position embedding on action tokens (GR00T add_pos_embed).
            # Added to action_hidden after ActionEncoder, before DiT.
            # State token (if used) is NOT given this embedding (matches GR00T).
            self.action_dit_add_pos_embed = getattr(config, "action_dit_add_pos_embed", True)
            if self.action_dit_add_pos_embed:
                # Embedding(max_seq_len=1024, D_dit), init normal(0, 0.02) per GR00T
                self.action_pos_embed = nn.Embedding(1024, _dit_inner)
                nn.init.normal_(self.action_pos_embed.weight, std=0.02)
            else:
                self.action_pos_embed = None

            # D5: AlternateVLDiT output_dim = D_dit (not action_dim).
            # A separate action_decoder MLP maps D_dit → action_dim, decoupling
            # DiT latent space from the action space (GR00T pattern).
            # D9: positional_embeddings=None — DiT internal sinusoidal PE is
            # disabled because we now inject position via action_pos_embed above.
            self.action_dit = AlternateVLDiT(
                num_attention_heads=config.action_dit_num_heads,
                attention_head_dim=config.action_dit_head_dim,
                output_dim=_dit_inner,
                num_layers=config.action_dit_num_layers,
                cross_attention_dim=config.hidden_size,
                interleave_self_attention=True,
                attend_text_every_n_blocks=config.action_dit_attend_text_every,
                image_only_cross_attn=getattr(config, 'action_dit_image_only_cross_attn', False),
                norm_type="ada_norm",
                positional_embeddings=None,
                dropout=0.0,
                final_dropout=False,
            )

            # D5: Action decoder MLP — maps DiT latent → velocity in action_dim space.
            # [B, T_a, D_dit] → [B, T_a, D_dit] → [B, T_a, action_dim]
            self.action_decoder = nn.Sequential(
                nn.Linear(_dit_inner, _dit_inner),
                nn.ReLU(),
                nn.Linear(_dit_inner, config.action_dim),
            )

            self.action_dit_num_ts_buckets = config.action_dit_num_ts_buckets
            # D2: s=0.999 (GR00T default) so τ ≤ 0.999; avoids bucket-1000 overflow
            # naturally (no need for nb-1 hack).
            self.rf = FlowMatchingScheduler(sample_method="beta", s=0.999)
            self.eoa_token_id = config.eoa_token_id

            # D10: VL Layer Norm (GR00T vlln) — normalises encoder_hidden_states
            # before DiT cross-attention to stabilise key/value magnitudes when
            # the LLM backbone is frozen.
            self.action_dit_use_vlln = getattr(config, "action_dit_use_vlln", True)
            if self.action_dit_use_vlln:
                self.vl_layer_norm = nn.LayerNorm(config.hidden_size)
            else:
                self.vl_layer_norm = nn.Identity()

            # Proprioceptive state conditioning (GR00T pattern).
            # use_state mirrors --joints from the bash script / DataArguments;
            # it is the authoritative on/off switch — NOT inferred from state_dim > 0.
            # Both fields are read directly (no getattr fallback).
            self.action_dit_use_state = config.use_state  # True = state conditioning active
            self.action_dit_state_dim = config.state_dim
            if self.action_dit_use_state:
                assert self.action_dit_state_dim > 0, (
                    "[Emu3MoE] config.use_state=True but config.state_dim=0. "
                    "Set state_dim to the proprioceptive dimension of your robot."
                )
                # D6: 2-layer MLP with ReLU (GR00T CategorySpecificMLP uses ReLU).
                # [B, state_dim] → [B, D_dit]; unsqueezed to [B, 1, D_dit] and prepended.
                self.state_encoder = nn.Sequential(
                    nn.Linear(self.action_dit_state_dim, _dit_inner),
                    nn.ReLU(),
                    nn.Linear(_dit_inner, _dit_inner),
                )
                # D7: State dropout — learnable mask_token replaces state_feat
                # at probability state_dropout_prob during training (GR00T pattern).
                self.state_dropout_prob = getattr(config, "state_dropout_prob", 0.0)
                if self.state_dropout_prob > 0:
                    self.state_mask_token = nn.Parameter(
                        0.02 * torch.randn(1, 1, _dit_inner)
                    )
                else:
                    self.state_mask_token = None
                print(
                    f"[ActionExpert] state conditioning enabled: "
                    f"state_dim={self.action_dit_state_dim} → D_dit={_dit_inner}, "
                    f"state_dropout_prob={self.state_dropout_prob}",
                    flush=True,
                )
            else:
                self.state_dropout_prob = 0.0
                self.state_mask_token = None
                print("[ActionExpert] state conditioning disabled (use_state=False)", flush=True)

            # Action expert type: "flow_matching" (default) or "reg" (direct regression).
            # Both modes share action_dit, vl_layer_norm, action_pos_embed, state_encoder.
            self.action_expert_type = getattr(config, "action_expert_type", "flow_matching")

            if self.action_expert_type == "reg":
                # Learnable per-frame query embedding — replaces ActionEncoder + noisy action.
                # [action_frames] → [B, T_a, D_dit]
                _action_frames = getattr(config, "action_frames", 15)
                self.learnable_action_embed = nn.Embedding(_action_frames, _dit_inner)
                nn.init.normal_(self.learnable_action_embed.weight, std=0.02)
                # Tanh-output decoder for direct action regression (values in (-1, 1)).
                # action_decoder (flow_matching) is still initialized above but unused in reg mode.
                self.action_decoder_reg = nn.Sequential(
                    nn.Linear(_dit_inner, _dit_inner),
                    nn.ReLU(),
                    nn.Linear(_dit_inner, config.action_dim)
                )

            print(
                f"[ActionExpert] GR00T-aligned: "
                f"DiT={config.action_dit_num_layers}L×{config.action_dit_num_heads}H×{config.action_dit_head_dim} "
                f"hidden={_dit_inner}, vlln={self.action_dit_use_vlln}, "
                f"pos_embed={self.action_dit_add_pos_embed}, "
                f"expert_type={self.action_expert_type}",
                flush=True,
            )
        else:
            self.action_experts = False

        assert not (config.action_experts and config.use_map_decoder), (
            "action_experts (flow matching) and use_map_decoder (MAP) are mutually "
            "exclusive — set exactly one to True."
        )

        # ── Image Reconstruction DiT (pixel-space, no VQ) ────────────────────
        # Auxiliary loss: reconstruct next_obs pixel patches from LLM hidden states
        # via x-prediction flow matching. Shares vl_layer_norm with action_dit when
        # action_experts is active; creates its own if not.
        self.enable_img_reconstruction = config.enable_img_reconstruction
        if self.enable_img_reconstruction:
            _img_inner = config.img_recon_dit_num_heads * config.img_recon_dit_head_dim  # e.g. 512
            _patch_dim = config.img_recon_patch_size ** 2 * 3                            # e.g. 192

            # Ensure vl_layer_norm exists (action_dit creates it; fallback if not).
            if not hasattr(self, 'vl_layer_norm'):
                self.vl_layer_norm = nn.LayerNorm(config.hidden_size)

            self.img_recon_patch_embed   = nn.Linear(_patch_dim, _img_inner)
            self.img_recon_pos_embed     = nn.Embedding(4096, _img_inner)
            nn.init.normal_(self.img_recon_pos_embed.weight, std=0.02)
            self.img_recon_patch_unembed = nn.Linear(_img_inner, _patch_dim)

            self.img_recon_dit = AlternateVLDiT(
                num_attention_heads=config.img_recon_dit_num_heads,
                attention_head_dim=config.img_recon_dit_head_dim,
                output_dim=_img_inner,
                num_layers=config.img_recon_dit_num_layers,
                cross_attention_dim=config.hidden_size,      # 4096
                interleave_self_attention=True,
                attend_text_every_n_blocks=2,
                image_only_cross_attn=True,
                norm_type="ada_norm",
                positional_embeddings=None,
                dropout=0.0,
                final_dropout=False,
            )
            self._img_recon_step = 0
            self._img_recon_save_dir = None  # set by trainer via set_img_recon_save_dir()
            print(
                f"[ImgReconDiT] pixel-space reconstruction: "
                f"DiT={config.img_recon_dit_num_layers}L×{config.img_recon_dit_num_heads}H×{config.img_recon_dit_head_dim} "
                f"patch_size={config.img_recon_patch_size}, loss_weight={config.img_recon_loss_weight}, "
                f"save_freq={config.img_recon_save_freq}",
                flush=True,
            )

        if config.use_map_decoder:
            self.map_action_decoder = MAPActionDecoder(
                hidden_size=config.hidden_size,
                embed_dim=config.map_decoder_embed_dim,
                action_frames=config.action_frames,
                action_dim=config.action_dim,
            )
            self.eoa_token_id = config.eoa_token_id

        # Multi-layer hidden state fusion for action expert conditioning.
        # action_expert_layers=None → old single-layer path, no fusion module.
        # action_expert_layers=[L1,L2,...] (K>1) → concat K layers then project H*K→H.
        # Only created when action experts OR MAP decoder are active.
        _use_any_action = config.action_experts or config.use_map_decoder
        self.action_expert_layers = getattr(config, "action_expert_layers", None)
        if self.action_expert_layers is not None and _use_any_action:
            _K = len(self.action_expert_layers)
            assert _K > 1, (
                f"[Emu3MoE] action_expert_layers must have >1 elements to enable multi-layer "
                f"fusion (got {self.action_expert_layers}). Use None for default single-layer behavior."
            )
            self.hidden_states_fusion = nn.Linear(
                config.hidden_size * _K, config.hidden_size, bias=False
            )
            print(
                f"[ActionExpert] Multi-layer fusion enabled: layers={self.action_expert_layers} "
                f"(K={_K}), hidden_states_fusion: Linear({config.hidden_size * _K}→{config.hidden_size})",
                flush=True,
            )
        else:
            self.hidden_states_fusion = None
            if self.action_expert_layers is not None and not _use_any_action:
                print(
                    "[ActionExpert] WARNING: action_expert_layers is set but no action expert is active. "
                    "hidden_states_fusion will not be created.",
                    flush=True,
                )

        # Scale for flow-matching / MAP losses only (LM CE still uses vision_loss_weight).
        self.action_loss_weight = config.action_loss_weight

        # Output head (same as Emu3ForCausalLM)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        
        # Placeholder for Vision Tokenizer submodule (raw_image mode).
        # IMPORTANT: must be None here so that post_init() / _init_weights() does NOT
        # visit the VQ codebook (nn.Embedding). The actual loading happens AFTER post_init().
        self.vision_tokenizer = None
        self.vision_processor = None
        self.visual_token_id_map = None
        self.vision_placeholder_id = None
        
        # Initialize weights and apply final processing
        self.post_init()

        # ── Vision Tokenizer: NOT loaded here ──────────────────────────────────
        # CRITICAL: HuggingFace's from_pretrained(torch_dtype=bfloat16) wraps the
        # entire __init__ inside a torch.set_default_dtype(bfloat16) context.
        # Any nested from_pretrained() call inside __init__ (e.g. loading VQGAN)
        # would therefore load weights in bfloat16, and a subsequent .float() cast
        # only changes the dtype tag — the values are already bf16-rounded, causing
        # a ~84% token match instead of the expected ~98%.
        #
        # Fix: vision_tokenizer is injected by the training script AFTER
        # Emu3MoE.from_pretrained() returns (i.e. outside the dtype context).
        # See inject_vision_tokenizer() / train_moe.py for the injection logic.
        if config.enable_vision_tokenizer:
            if config.vision_tokenizer_path is None:
                raise ValueError(
                    "vision_tokenizer_path must be set when enable_vision_tokenizer=True"
                )
            # The dataset workers apply the image processor before the forward pass.
            self.vision_placeholder_id = config.vision_placeholder_token_id
            # visual_token_id_map built lazily on first forward pass
            self.visual_token_id_map = None
            
            print(f"✅ Vision Tokenizer loaded and frozen (codebook intact)")
            print(f"   Placeholder token ID: {self.vision_placeholder_id}")
            print(f"   Visual token mapping: lazy-init on first forward pass (codebook_size=32768)")
            print("="*80)
        
    def train(self, mode: bool = True):
        """Override train() to keep frozen modules permanently in eval mode.

        - vision_tokenizer: BatchNorm3d must use running stats (pretrained).
        - LLM backbone: when frozen via freeze_llm_backbone(), keep eval mode
          so dropout is disabled and LayerNorm uses running stats.
        """
        super().train(mode)
        if self.vision_tokenizer is not None:
            self.vision_tokenizer.eval()   # BatchNorm3d must use running stats
        # Keep frozen LLM backbone in eval mode (Trainer calls train() every step).
        # Use _backbone_frozen flag instead of checking requires_grad, because in LoRA mode
        # model.model contains trainable lora_A/lora_B params even though base weights are frozen.
        if getattr(self, "_backbone_frozen", False):
            self.model.eval()
        return self

    def freeze_llm_backbone(self) -> None:
        """Freeze the LLM backbone and lm_head; action expert modules remain trainable."""
        self.model.requires_grad_(False)
        self.lm_head.requires_grad_(False)
        self._backbone_frozen = True
        n_frozen = sum(1 for p in self.model.parameters()) + sum(1 for p in self.lm_head.parameters())
        n_train  = sum(1 for p in self.parameters() if p.requires_grad)
        print(
            f"[freeze_llm_backbone] Frozen {n_frozen} params in model+lm_head; "
            f"{n_train} params remain trainable.",
            flush=True,
        )

    def apply_lora(
        self,
        lora_apply_to: list,
        lora_r: int,
        lora_alpha: float,
        lora_dropout: float,
        lora_backbone_target_modules: list,
        lora_action_target_modules: list,
    ) -> None:
        """Inject LoRA adapters in-place via PEFT inject_adapter_in_model.

        Does NOT wrap the model in PeftModel — Emu3MoE.forward() interface is unchanged.
        LoRA weights (lora_A/lora_B) are stored in the model's state_dict and saved/loaded
        via the standard HuggingFace checkpoint mechanism.

        Operation order (prevents requires_grad leakage):
          1. Build target_modules list from scope
          2. Inject LoRA adapters (lora_A/B created with requires_grad=True)
          3. Freeze scoped sections via requires_grad_(False) — temporarily freezes lora_A/B
          4. Re-enable lora_A/B params explicitly
          5. Re-enable non-DiT action expert modules (always fully trainable)

        vision_tokenizer is stored via object.__setattr__ (outside PyTorch _modules registry),
        so it is invisible to named_modules() / parameters() / requires_grad_().
        Its requires_grad=False state (set in inject_vision_tokenizer) is untouched here.
        """
        from peft import LoraConfig, inject_adapter_in_model  # inject_adapter_in_model is in peft.mapping (PEFT ≥0.7)

        backbone_scope = "backbone" in lora_apply_to
        action_scope   = "action"   in lora_apply_to

        if not backbone_scope and not action_scope:
            raise ValueError(
                f"[apply_lora] lora_apply_to={lora_apply_to} has no valid scope key. "
                "Expected 'backbone' and/or 'action'."
            )

        # Step 1: Build merged target_modules (backbone names and DiT names are non-overlapping)
        target_modules = []
        if backbone_scope:
            target_modules.extend(lora_backbone_target_modules)
        if action_scope:
            target_modules.extend(lora_action_target_modules)

        # Step 2: Inject LoRA adapters in-place (no PeftModel wrapper)
        lora_config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=target_modules,
            bias="none",
        )
        inject_adapter_in_model(lora_config, self)

        # Step 3: Freeze scoped sections (also temporarily freezes the newly injected lora_A/B)
        if backbone_scope:
            self.model.requires_grad_(False)
            self.lm_head.requires_grad_(False)
        if action_scope and hasattr(self, "action_dit"):
            self.action_dit.requires_grad_(False)

        # Step 4: Re-enable LoRA adapter params
        n_lora = 0
        for name, param in self.named_parameters():
            if "lora_A" in name or "lora_B" in name:
                param.requires_grad_(True)
                n_lora += 1
        if n_lora == 0:
            logging.warning(
                "[apply_lora] No LoRA parameters found after injection. "
                f"target_modules={target_modules} — verify these names exist in the model."
            )

        # Step 5: Re-enable non-DiT action expert modules (always fully trainable)
        _ACTION_EXPERT_ATTRS = [
            "action_encoder", "action_pos_embed", "action_decoder",
            "action_decoder_reg", "learnable_action_embed",
            "vl_layer_norm", "state_encoder", "hidden_states_fusion",
        ]
        for attr in _ACTION_EXPERT_ATTRS:
            m = getattr(self, attr, None)
            if m is not None:
                m.requires_grad_(True)
        if hasattr(self, "state_mask_token") and self.state_mask_token is not None:
            self.state_mask_token.requires_grad_(True)

        # If action_dit is NOT LoRA-scoped, keep it fully trainable
        if not action_scope and hasattr(self, "action_dit"):
            self.action_dit.requires_grad_(True)

        self._backbone_frozen = backbone_scope

        n_total     = sum(p.numel() for p in self.parameters())
        n_trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(
            f"[apply_lora] scope={lora_apply_to}  r={lora_r}  alpha={lora_alpha}  "
            f"lora_params={n_lora}  "
            f"trainable={n_trainable:,} / total={n_total:,} ({100*n_trainable/n_total:.2f}%)",
            flush=True,
        )

    def inject_vision_tokenizer(self, path: str) -> None:
        """Load VQGAN in true fp32 and store it as an unregistered Python attribute.

        This MUST be called from the training script AFTER Emu3MoE.from_pretrained()
        returns, because HuggingFace wraps __init__ inside a
        torch.set_default_dtype(torch_dtype) context — any from_pretrained() call
        inside __init__ would load weights in bf16 if torch_dtype=bfloat16, leaving
        values bf16-rounded even after .float().

        Storing with object.__setattr__ keeps the VQGAN outside PyTorch's _modules
        registry, so DeepSpeed ZeRO3 never shards or casts its parameters.
        """
        print("=" * 80, flush=True)
        print("[inject_vision_tokenizer] Loading VQGAN in true fp32 (outside HF context)...")
        print(f"  path: {path}", flush=True)
        # Use the current device if available, otherwise fallback to CPU
        _device = torch.cuda.current_device() if torch.cuda.is_available() else "cpu"
        _vt = Emu3VisionVQModel.from_pretrained(path).to(_device).eval().float()
        for _p in _vt.parameters():
            _p.requires_grad = False
        object.__setattr__(self, 'vision_tokenizer', _vt)
        _w = _vt.encoder.conv_in.weight.data.float()
        print(f"  conv_in.weight dtype={_vt.encoder.conv_in.weight.dtype} "
              f"val[:2]={_w[:2,0,0,0].tolist()}  (expected: [-0.07208, 0.09409])", flush=True)
        print("=" * 80, flush=True)

    def compute_attention_stats(self, attention_weights, token_type_ids):
        """
        计算注意力权重统计信息（仅用于 logging，不参与训练）
        基于参考项目的 compute_dc_loss 方法，但只返回统计信息
        
        Args:
            attention_weights: (B, H, S, S) - 最后一层的注意力权重
            token_type_ids: (B, S) - Token 类型 ID
            
        Returns:
            rhos_to_log: dict - 各类型 token 的注意力统计信息
        
        Note:
            TOKEN_TYPE constants are imported from models.constants
        """
        # 计算平均注意力：(B, H, S, S) -> (B, S, S)
        avg_attn = attention_weights.mean(dim=1)  # (B, S, S)
        
        # 计算每个 token 对 video tokens 的注意力密度 rho
        is_video = (token_type_ids == TOKEN_TYPE_VIDEO).to(avg_attn.dtype)  # (B, S)
        rho = torch.bmm(avg_attn, is_video.unsqueeze(-1)).squeeze(-1)  # (B, S)
        
        rhos_to_log = {}

        # Union-aware rho helper — no sync, compatible with distributed training.
        def _rho_for_types(type_ids_tuple):
            q_mask = torch.zeros_like(token_type_ids, dtype=avg_attn.dtype)
            for tid in type_ids_tuple:
                q_mask = q_mask + (token_type_ids == tid).to(avg_attn.dtype)
            q_mask = q_mask.clamp(max=1.0)  # union, not sum
            num_q = q_mask.sum()
            q_exists = (num_q > 0).float()
            return ((rho.float() * q_mask.float()).sum() / (num_q.float() + 1e-9)) * q_exists

        # rho_img: all obs image token types (TYPE_IMG=3, CURRENT_OBS=6, NEXT_OBS=7)
        rhos_to_log["rho_img"]     = _rho_for_types((TOKEN_TYPE_IMG, TOKEN_TYPE_CURRENT_OBS, TOKEN_TYPE_NEXT_OBS))
        # per-obs-type breakdown (only present in next_special lagged mode)
        rhos_to_log["rho_current"] = _rho_for_types((TOKEN_TYPE_CURRENT_OBS,))
        rhos_to_log["rho_next"]    = _rho_for_types((TOKEN_TYPE_NEXT_OBS,))
        # unchanged metrics
        rhos_to_log["rho_action"]  = _rho_for_types((TOKEN_TYPE_ACTION,))
        rhos_to_log["rho_prog"]    = _rho_for_types((TOKEN_TYPE_PROG,))

        return rhos_to_log

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def set_input_embeddings(self, value):
        self.model.embed_tokens = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def set_decoder(self, decoder):
        self.model = decoder

    def get_decoder(self):
        return self.model

    def _initialize_visual_token_map(self, tokenizer):
        """Map Emu3 VisionVQ indices to the active tokenizer's special token IDs."""
        tokens = [self.config.visual_token_pattern.format(token_id=i) for i in range(32768)]
        # These are registered vocabulary entries. Running BPE on every string
        # adds minutes to startup and a disk cache can outlive its vocabulary.
        ids = tokenizer.convert_tokens_to_ids(tokens)
        for token, token_id in zip(tokens, ids):
            if token_id is None or not 0 <= token_id < self.config.vocab_size:
                raise ValueError(f"Invalid visual token {token!r} in the Emu3 vocabulary")
        if len(ids) != len(tokens) or len(set(ids)) != len(tokens):
            raise ValueError("Expected 32768 distinct Emu3 visual token IDs")
        self.visual_token_id_map = torch.tensor(ids, dtype=torch.long, device=self.device)

    def _generate_visual_token_ids(self, vision_tokens, tokenizer):
        """
        将 vision tokens (codebook indices) 转换为对应的 token IDs。
        
        使用预计算的映射表进行查表，而不是调用tokenizer（极快！）
        
        Args:
            vision_tokens: Tensor [N_frames, H, W] - Codebook indices (0-32767)
            tokenizer: Tokenizer (unused, kept for API compatibility)
        
        Returns:
            vision_token_ids: List[int] - 每个 codebook index 对应的 token ID
        """
        # 使用预计算的映射表进行查表（极快！）
        # vision_tokens: [N_frames, H, W] -> flatten -> [N*H*W]
        vision_tokens_flat = vision_tokens.flatten()  # Tensor on GPU
        
        # 直接用tensor索引查表（GPU操作，微秒级）
        vision_token_ids_tensor = self.visual_token_id_map[vision_tokens_flat]
        
        # 转为list（与原API兼容）
        vision_token_ids = vision_token_ids_tensor.tolist()
        
        return vision_token_ids
    
    def _replace_vision_placeholders(self, input_ids, raw_images, tokenizer, labels=None):
        """
        用真实 vision tokens 替换占位符。

        核心流程：
        1. vision_tokenizer.encode → codebook indices (shape-grouped batching)
        2. _generate_visual_token_ids → visual token IDs（不包含 boi/size/img/eof/eoi）
        3. 替换 input_ids 中的 placeholder_id
        4. 如果提供了 labels，也替换 labels 中的占位符（只替换非 -100 位置）

        ⚠️  关键：只替换 visual token 占位符！
        boi/size/img/eof/eoi 已经在 Dataset 中正确生成，不需要替换。

        Args:
            input_ids: [B, S] - 包含占位符的序列
            raw_images: List[List[Tensor[C,H,W]]] — unified list format from ImageLoadingCollator;
                len(raw_images[b]) is the frame count for sample b (no padding).
            tokenizer: Tokenizer
            labels: [B, S] - 训练标签（可选）

        Returns:
            input_ids: [B, S] - 替换后的序列（形状不变）
            labels: [B, S] - 替换后的标签（如果 provide）或 None
        """
        assert isinstance(raw_images, list), (
            "_replace_vision_placeholders expects raw_images as List[List[Tensor[C,H,W]]] "
            "(unified list format from ImageLoadingCollator), "
            f"got {type(raw_images)}"
        )
        B = len(raw_images)
        device = input_ids.device

        # 对每个 batch 单独处理
        all_vision_ids = []

        for b in range(B):
            # Frame count comes directly from the list — no padding, no num_images needed
            sample_images = raw_images[b]

            if len(sample_images) == 0:
                all_vision_ids.append([])
                continue

            # Shape-grouped batching: group frames by spatial dims, encode each group as a
            # single batch with the VQGAN, then re-interleave token IDs in original order.
            # Per sample there are at most 2 shape groups (agent frames + task video frames).
            # When all frames share the same shape they form one group — same batch efficiency
            # as the old torch.stack path.
            with torch.no_grad():
                shape_to_imgs = {}
                shape_to_idxs = {}
                for i, img in enumerate(sample_images):
                    s = img.shape  # (C, H, W)
                    if s not in shape_to_imgs:
                        shape_to_imgs[s] = []
                        shape_to_idxs[s] = []
                    shape_to_imgs[s].append(img)
                    shape_to_idxs[s].append(i)

                all_ids_by_pos = [None] * len(sample_images)
                for shape, imgs in shape_to_imgs.items():
                    batch = torch.stack(imgs).float().to(device)   # [K, C, H, W]
                    tokens = self.vision_tokenizer.encode(batch)    # [K, H//8, W//8]
                    for k, global_i in enumerate(shape_to_idxs[shape]):
                        all_ids_by_pos[global_i] = self._generate_visual_token_ids(
                            tokens[k:k+1], tokenizer               # [1, H//8, W//8]
                        )
                vision_ids_b = [id_ for ids in all_ids_by_pos for id_ in ids]

            all_vision_ids.append(vision_ids_b)
        
        # 找到占位符位置并替换（逐 batch 处理）
        input_ids = input_ids.clone()
        if labels is not None:
            labels = labels.clone()  # 避免修改原始 labels
        
        for b in range(B):
            # 该 batch 的 mask（只找 placeholder_id）
            mask_b = (input_ids[b] == self.vision_placeholder_id)
            num_placeholders_b = mask_b.sum().item()
            
            # 验证数量匹配
            if num_placeholders_b != len(all_vision_ids[b]):
                n_frames = len(raw_images[b])
                shape_info = f"List[List[Tensor]], sample {b}: {[x.shape for x in raw_images[b]]}"

                raise ValueError(
                    f"Placeholder count mismatch in batch {b}!\n"
                    f"  Expected {num_placeholders_b} placeholders (placeholder_id={self.vision_placeholder_id}) in input_ids[{b}]\n"
                    f"  Got {len(all_vision_ids[b])} vision token IDs\n"
                    f"  Raw images: {shape_info}\n"
                    f"  Frames for batch {b}: {n_frames}\n"
                    f"\n"
                    f"  Debugging info:\n"
                    f"    - input_ids[{b}] length: {len(input_ids[b])}\n"
                    f"    - Number of placeholder_id in input_ids[{b}]: {num_placeholders_b}\n"
                    f"    - Number of frames: {n_frames}\n"
                    f"    - Generated visual tokens: {len(all_vision_ids[b])}\n"
                    f"\n"
                    f"  Possible causes:\n"
                    f"    1. Dataset's placeholder shape doesn't match actual image resize\n"
                    f"    2. Placeholder token ID is incorrect\n"
                    f"    3. Some visual tokens were not marked as placeholders in Dataset"
                )
            
            # 替换该 batch 的占位符
            vision_ids_tensor = torch.tensor(
                all_vision_ids[b], 
                dtype=torch.long, 
                device=device
            )
            input_ids[b][mask_b] = vision_ids_tensor
            
            # 如果提供了 labels，从替换后的 input_ids 复制到 labels（仅当不是 -100 时）
            if labels is not None:
                # 找到既是占位符又不是 -100 的位置
                replace_mask = mask_b & (labels[b] != -100)
                # 直接复制 input_ids 到 labels
                labels[b][replace_mask] = input_ids[b][replace_mask]
        
        
        if labels is not None:
            return input_ids, labels
        else:
            return input_ids, None
    
    @add_start_docstrings_to_model_forward(EMU3_INPUTS_DOCSTRING)
    @replace_return_docstrings(output_type=CausalLMOutputWithPast, config_class=_CONFIG_FOR_DOC)
    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        action: Optional[torch.Tensor] = None,
        loss_weights: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.LongTensor] = None,
        raw_images: Optional[list] = None,  # List[List[Tensor[C,H,W]]] from ImageLoadingCollator
        tokenizer = None,  # 新增：用于 vision tokens 格式化
        agent_obs_start: Optional[torch.LongTensor] = None,  # [B] position after "Agent Image Begin"
        robot_state: Optional[torch.Tensor] = None,  # [B, state_dim] proprioceptive state; required when state_dim > 0
        next_obs_images: Optional[torch.Tensor] = None,  # [B, n_views, 3, H, W] raw next_obs pixels for img_recon loss
        current_obs_images: Optional[torch.Tensor] = None,  # [B, n_views, 3, H, W] raw current_obs pixels for img_recon query
        action_component_slices: Optional[dict] = None,  # {short_name: (start, end)} for per-component loss logging
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        r"""
        Args:
            labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
                Labels for computing the masked language modeling loss. Indices should either be in `[0, ...,
                config.vocab_size]` or -100 (see `input_ids` docstring). Tokens with indices set to `-100` are ignored
                (masked), the loss is only computed for the tokens with labels in `[0, ..., config.vocab_size]`.

        Returns:
            Example output will be the same as in Emu3ForCausalLM, with the inclusion of MoE-based processing.
        """
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        
        # 新增：如果有原始图像，进行 tokenization 和占位符替换
        if raw_images is not None and self.vision_tokenizer is not None:
            if tokenizer is None:
                raise ValueError("tokenizer is required when raw_images is provided")
            
            if self.visual_token_id_map is None:
                self._initialize_visual_token_map(tokenizer)
            
            # 替换 input_ids 和 labels 中的占位符
            input_ids, labels = self._replace_vision_placeholders(
                input_ids, raw_images, tokenizer, labels
            )

            # next_special: after placeholders are resolved, replace next_obs visual tokens
            # (TOKEN_TYPE_NEXT_OBS) in input_ids.
            # Labels at those positions keep the actual visual token IDs so the model
            # still learns to predict next_obs visual tokens.
            # eoa_obs_token (type TOKEN_TYPE_IMG, not TOKEN_TYPE_NEXT_OBS) is preserved
            # for _extract_map_tokens boundary.
            # Backward compat: treat bool True as "special", bool False/None as disabled.
            _next_special = getattr(self.config, 'next_special', None)
            if _next_special is True:  _next_special = "special"
            if _next_special is False: _next_special = None
            if (_next_special in ("special", "current")
                    and token_type_ids is not None
                    and (token_type_ids == TOKEN_TYPE_NEXT_OBS).any()):
                next_obs_mask = (token_type_ids == TOKEN_TYPE_NEXT_OBS)
                # input_ids is already a clone from _replace_vision_placeholders; safe in-place
                if _next_special == "special":
                    # Original: fill all next_obs positions with the same special token
                    input_ids[next_obs_mask] = self.config.next_obs_token_id
                else:  # "current": fill each next_obs[k] with the matching current_obs[k] token
                    current_obs_mask = (token_type_ids == TOKEN_TYPE_CURRENT_OBS)
                    for b in range(input_ids.shape[0]):
                        cur_tokens = input_ids[b][current_obs_mask[b]]   # [K]
                        nxt_count = next_obs_mask[b].sum()
                        assert cur_tokens.shape[0] == nxt_count, (
                            f"next_special='current': current_obs K={cur_tokens.shape[0]} "
                            f"!= next_obs K={nxt_count} at batch index {b}"
                        )
                        input_ids[b][next_obs_mask[b]] = cur_tokens

        has_attn_logging = getattr(self.config, "enable_attn_logging", False)
        if has_attn_logging and self.training:
            output_attentions = True
        
        # When multi-layer fusion is active, we need all layer hidden states.
        # Force output_hidden_states=True so outputs.hidden_states is populated.
        _need_all_layers = (
            self.action_expert_layers is not None
            and (self.action_experts or getattr(self, 'map_action_decoder', None) is not None)
        )
        _output_hidden_states = output_hidden_states or _need_all_layers

        # Decoder outputs consists of (dec_features, layer_state, dec_hidden, dec_attn)
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=_output_hidden_states,
            return_dict=return_dict,
        )

        hidden_states = outputs[0]  # last-layer hidden states [B, S, H]
        attentions = outputs.attentions  # 获取 attention weights

        seq_len = hidden_states.shape[1]

        # ── Section 1: LLM logits ────────────────────────────────────────────────
        if self.config.pretraining_tp > 1:
            lm_head_slices = self.lm_head.weight.split(self.vocab_size // self.config.pretraining_tp, dim=0)
            logits = [F.linear(hidden_states, lm_head_slices[i]) for i in range(self.config.pretraining_tp)]
            logits = torch.cat(logits, dim=-1)
        else:
            logits = self.lm_head(hidden_states)
        logits = logits.float()

        # ── Section 2: LM loss ───────────────────────────────────────────────────
        loss = None
        if labels is not None:
            # Shift so that tokens < n predict n
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()

            # Flatten the tokens
            shift_logits = shift_logits.view(-1, self.config.vocab_size)
            shift_labels = shift_labels.view(-1)
            # Enable model parallelism
            shift_labels = shift_labels.to(shift_logits.device)

            if loss_weights is not None:
                shift_weights = loss_weights[..., 1:].contiguous().view(-1).to(shift_logits.device)
                loss_fct = CrossEntropyLoss(reduction='none')
                loss_per_token = loss_fct(shift_logits, shift_labels)

                valid_mask = shift_labels != -100
                weighted_loss = loss_per_token * shift_weights
                # sum_weights = (shift_weights * valid_mask.float()).sum()
                # loss = weighted_loss.sum() / (sum_weights + 1e-9)
                loss = weighted_loss.sum() / (valid_mask.float().sum() + 1e-9)

                if token_type_ids is not None and self.training:
                    if wandb.run is not None:
                        is_main_process = not dist.is_initialized() or dist.get_rank() == 0
                        if is_main_process:
                            shift_token_types = token_type_ids[..., 1:].contiguous().view(-1).to(shift_logits.device)
                            log_dict = {}
                            # Combined agent_img_loss: TOKEN_TYPE_IMG (default) +
                            # TOKEN_TYPE_CURRENT_OBS + TOKEN_TYPE_NEXT_OBS (next_special).
                            # Keeps the metric backward-compatible across training modes.
                            _AGENT_IMG_TYPE_IDS = (TOKEN_TYPE_IMG, TOKEN_TYPE_CURRENT_OBS, TOKEN_TYPE_NEXT_OBS)
                            agent_img_mask_combined = torch.zeros_like(valid_mask)
                            for _t in _AGENT_IMG_TYPE_IDS:
                                agent_img_mask_combined = agent_img_mask_combined | (shift_token_types == _t)
                            agent_img_mask_combined = agent_img_mask_combined & valid_mask
                            if agent_img_mask_combined.any():
                                log_dict["train/agent_img_loss"] = loss_per_token[agent_img_mask_combined].mean().item()
                            # Per-type breakdown: task_video/instruction/action/progress
                            # unchanged; current_obs (6) and next_obs (7) are new for next_special.
                            type_names = {
                                1: "task_video",
                                2: "instruction",
                                4: "action",
                                5: "progress",
                                6: "current_obs",
                                7: "next_obs",
                            }
                            for type_id, name in type_names.items():
                                mask = (shift_token_types == type_id) & valid_mask
                                if mask.any():
                                    type_loss = loss_per_token[mask].mean()
                                    log_dict[f"train/{name}_loss"] = type_loss.item()

                            # Log Attention Logging specific metrics
                            if has_attn_logging and attentions is not None:
                                last_layer_attn = attentions[-1]
                                attn_stats = self.compute_attention_stats(last_layer_attn, token_type_ids)
                                for name, val in attn_stats.items():
                                    log_dict[f"train/{name}"] = val.item()

                            wandb.log(log_dict, commit=False)

            elif self.use_weight:
                weights = torch.ones(self.config.vocab_size)
                vision_token_range = range(self.bov_token_id, self.eov_token_id + 1)
                weights[vision_token_range] = self.vision_loss_weight
                loss_fct = CrossEntropyLoss(weight=weights.to(logits.device))
                loss = loss_fct(shift_logits, shift_labels)

            else:
                loss_fct = CrossEntropyLoss()
                loss = loss_fct(shift_logits, shift_labels)

        # ── Section 3: Action expert loss (flow_matching or reg) ────────────────
        if action is not None and self.action_experts and self.training:
            # Extract visual and text token hidden states for DiT cross-attention condition.
            # RuntimeError raised automatically if any marker token is absent.
            if self.action_expert_layers is not None:
                # Multi-layer fusion: select K layers, concat, project → [B,S,H], extract tokens
                visual_hs, text_hs = self._fuse_multilayer_hidden_states(
                    outputs.hidden_states, input_ids
                )
            else:
                # Default: use last-layer hidden states directly
                visual_hs, text_hs = self._extract_map_tokens(hidden_states, input_ids)

            if self.action_expert_type == "reg":
                # Direct regression: predict action in one pass, MSE vs GT.
                pred = self.forward_action_reg(
                    action.shape[1], visual_hs, text_hs, robot_state=robot_state
                )
                loss_action = F.mse_loss(pred, action.to(pred.dtype))
                loss_key = "train/reg_action_loss"
            elif self.action_expert_type == "x_prediction":
                # Flow matching with x₀-prediction: same noisy input as flow_matching but
                # model predicts clean action directly (target = x₀ = action, not velocity).
                noise = torch.randn_like(action, dtype=action.dtype)
                tau = self.rf.sample_t(noise.shape[0]).to(device=noise.device, dtype=noise.dtype)
                tau_expand = tau.view(-1, 1, 1)
                noise_action = (1 - tau_expand) * noise + tau_expand * action
                x0_pred = self.forward_action(noise_action, tau, visual_hs, text_hs, robot_state=robot_state)
                # Element-wise MSE [B, T_a, action_dim] — reused for per-component logging.
                _err = F.mse_loss(action, x0_pred, reduction='none')  # [B, T_a, action_dim]
                # Per-sample MSE [B]; stored for trainer-side tracing.
                _per_sample_loss = _err.mean(dim=[1, 2])
                if getattr(self, "trace_action_loss", False):
                    self._last_per_sample_action_loss = _per_sample_loss.detach()
                    self._last_gt_action = action.detach().cpu()
                    self._last_pred_action = x0_pred.detach().cpu()
                loss_action = _per_sample_loss.mean()
                loss_key = "train/xpred_action_loss"
            else:
                # flow_matching: GR00T convention.
                # noisy = (1-tau)*noise + tau*action  (tau=0: noise, tau=1: clean)
                # velocity target = action - noise
                noise = torch.randn_like(action, dtype=action.dtype)
                tau = self.rf.sample_t(noise.shape[0]).to(device=noise.device, dtype=noise.dtype)
                tau_expand = tau.view(-1, 1, 1)
                noise_action = (1 - tau_expand) * noise + tau_expand * action
                velo_pred = self.forward_action(noise_action, tau, visual_hs, text_hs, robot_state=robot_state)
                loss_action = F.mse_loss(action - noise, velo_pred)
                loss_key = "train/fm_conti_action_loss"

            if loss is not None:
                loss += loss_action * self.action_loss_weight
            if wandb.run is not None:
                is_main_process = not dist.is_initialized() or dist.get_rank() == 0
                if is_main_process:
                    _w = self.action_loss_weight
                    _log_dict = {loss_key: (loss_action * _w).detach().item()}
                    # Per-component breakdown — only available for x_prediction (has _err).
                    if action_component_slices and self.action_expert_type == "x_prediction":
                        for comp_name, (s, e) in action_component_slices.items():
                            _comp_loss = _err[..., s:e].mean()
                            _log_dict[f"train/xpred_{comp_name}_loss"] = (_comp_loss * _w).detach().item()
                    wandb.log(_log_dict, commit=False)
        elif self.action_experts and self.training:
            print(
                f"[ActionExpert/{getattr(self, 'action_expert_type', 'flow_matching')}] "
                "WARNING: action is None — loss skipped. Check collator forwards continuous_action.",
                flush=True,
            )

        # ── Section 4: MAP action decoder loss ───────────────────────────────────
        if getattr(self, 'map_action_decoder', None) is not None and self.training:
            if action is None:
                print("[ActionExpert/MAP] WARNING: action is None — MAP decoder loss skipped. "
                      "Check that collator forwards continuous_action.", flush=True)
            elif input_ids is not None:
                if self.action_expert_layers is not None:
                    visual_hs, text_hs = self._fuse_multilayer_hidden_states(
                        outputs.hidden_states, input_ids
                    )
                else:
                    visual_hs, text_hs = self._extract_map_tokens(hidden_states, input_ids)
                # RuntimeError raised automatically if any marker token is absent
                pred = self.map_action_decoder(text_hs, visual_hs)  # [B, T_a, action_dim]
                loss_map = F.l1_loss(pred, action.to(pred.dtype))
                loss = loss + loss_map * self.action_loss_weight
                if wandb.run is not None:
                    is_main_process = not dist.is_initialized() or dist.get_rank() == 0
                    if is_main_process:
                        wandb.log({"train/conti_action_loss": (loss_map * self.action_loss_weight).detach().item()}, commit=False)

        # ── Section 4: Pixel-space image reconstruction loss ─────────────────
        if (self.enable_img_reconstruction
                and next_obs_images is not None
                and current_obs_images is not None
                and token_type_ids is not None
                and labels is not None
                and self.training):
            img_recon_loss = self._compute_img_recon_loss(
                hidden_states, token_type_ids, labels, next_obs_images, current_obs_images
            )
            if img_recon_loss is not None:
                if loss is not None:
                    loss = loss + self.config.img_recon_loss_weight * img_recon_loss
                if wandb.run is not None:
                    is_main_process = not dist.is_initialized() or dist.get_rank() == 0
                    if is_main_process:
                        wandb.log({"train/img_recon_loss": img_recon_loss.detach().item()}, commit=False)

        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    def prepare_inputs_for_generation(
        self, input_ids, past_key_values=None, attention_mask=None, inputs_embeds=None, **kwargs
    ):
        if past_key_values is not None:
            if isinstance(past_key_values, Cache):
                cache_length = past_key_values.get_seq_length()
                past_length = past_key_values.seen_tokens
                max_cache_length = past_key_values.get_max_length()
            else:
                cache_length = past_length = past_key_values[0][0].shape[2]
                max_cache_length = None

            # Keep only the unprocessed tokens:
            # 1 - If the length of the attention_mask exceeds the length of input_ids, then we are in a setting where
            # some of the inputs are exclusivelly passed as part of the cache (e.g. when passing input_embeds as
            # input)
            if attention_mask is not None and attention_mask.shape[1] > input_ids.shape[1]:
                input_ids = input_ids[:, -(attention_mask.shape[1] - past_length) :]
            # 2 - If the past_length is smaller than input_ids', then input_ids holds all input tokens. We can discard
            # input_ids based on the past_length.
            elif past_length < input_ids.shape[1]:
                input_ids = input_ids[:, past_length:]
            # 3 - Otherwise (past_length >= input_ids.shape[1]), let's assume input_ids only has unprocessed tokens.

            # If we are about to go beyond the maximum cache length, we need to crop the input attention mask.
            if (
                max_cache_length is not None
                and attention_mask is not None
                and cache_length + input_ids.shape[1] > max_cache_length
            ):
                attention_mask = attention_mask[:, -max_cache_length:]

        position_ids = kwargs.get("position_ids", None)
        if attention_mask is not None and position_ids is None:
            # create position_ids on the fly for batch generation
            position_ids = attention_mask.long().cumsum(-1) - 1
            position_ids.masked_fill_(attention_mask == 0, 1)
            if past_key_values:
                position_ids = position_ids[:, -input_ids.shape[1] :]

        # if `inputs_embeds` are passed, we only want to use them in the 1st generation step
        if inputs_embeds is not None and past_key_values is None:
            model_inputs = {"inputs_embeds": inputs_embeds}
        else:
            model_inputs = {"input_ids": input_ids}

        model_inputs.update(
            {
                "position_ids": position_ids,
                "past_key_values": past_key_values,
                "use_cache": kwargs.get("use_cache"),
                "attention_mask": attention_mask,
            }
        )
        return model_inputs

    @staticmethod
    def _reorder_cache(past_key_values, beam_idx):
        reordered_past = ()
        for layer_past in past_key_values:
            reordered_past += (
                tuple(past_state.index_select(0, beam_idx.to(past_state.device)) for past_state in layer_past),
            )
        return reordered_past

    def _compute_img_recon_loss(
        self,
        hidden_states: torch.Tensor,      # [1, S, 4096]
        token_type_ids: torch.Tensor,     # [1, S]
        labels: torch.Tensor,            # [1, S]
        next_obs_images: torch.Tensor,    # [1, n_views, 3, H, W]
        current_obs_images: torch.Tensor, # [1, n_views, 3, H, W]
    ) -> Optional[torch.Tensor]:
        """Pixel-space frame prediction: current_obs patches → DiT + next_obs hs → next_obs patches.

        B=1 assumed.  n_views is the batch dimension.
        Query = current_obs pixel patches (embedded), cross-attn condition = next_obs LLM hs.
        No flow matching / noise — deterministic prediction of next frame from current frame.
        """
        n_views, _, H, W = next_obs_images.shape[1:]
        _ps   = self.config.img_recon_patch_size               # 8
        _pdim = _ps * _ps * 3                                   # 192
        K     = (H // _ps) * (W // _ps)                         # e.g. 400
        _dtype = self.img_recon_patch_embed.weight.dtype
        device = hidden_states.device

        # ── Extract next_obs LLM hidden states (visual tokens only) ──
        nxt_mask = (token_type_ids[0] == TOKEN_TYPE_NEXT_OBS)    # [S]
        if not nxt_mask.any():
            return None
        all_nxt_hs     = hidden_states[0, nxt_mask]              # [N_nxt, 4096]
        all_nxt_labels = labels[0, nxt_mask]                     # [N_nxt]

        is_visual = (
            (all_nxt_labels >= self.config.bov_token_id)
            & (all_nxt_labels <= self.config.eov_token_id)
        )
        assert is_visual.sum() == n_views * K, (
            f"[img_recon] visual next_obs tokens {is_visual.sum()} != "
            f"n_views({n_views}) × K({K}). "
            f"Total next_obs tokens (incl. formatting) = {nxt_mask.sum()}"
        )
        nxt_hs = all_nxt_hs[is_visual].view(n_views, K, -1)     # [n_views, K, 4096]

        # ── Patchify current_obs (query) and next_obs (target) ──
        def _patchify(imgs_bv):                                   # [n_views, 3, H, W] → [n_views, K, P]
            p = imgs_bv.unfold(2, _ps, _ps).unfold(3, _ps, _ps)
            return p.permute(0, 2, 3, 4, 5, 1).contiguous().view(n_views, K, _pdim)

        cur_patches = _patchify(current_obs_images[0].to(_dtype)) # [n_views, K, P]
        nxt_patches = _patchify(next_obs_images[0].to(_dtype))    # [n_views, K, P]  (target)

        # ── Query: current_obs patch embedding ──
        query_h = self.img_recon_patch_embed(cur_patches)          # [n_views, K, D_dit]
        query_h = query_h + self.img_recon_pos_embed(
            torch.arange(K, device=device)
        )                                                          # broadcast [K, D_dit]

        # ── Condition: next_obs LLM hidden states ──
        t_disc = torch.zeros(n_views, device=device, dtype=torch.long)  # dummy timestep
        encoder_hs = self.vl_layer_norm(nxt_hs.to(_dtype))        # [n_views, K, 4096]
        ones = torch.ones(n_views, K, dtype=torch.bool, device=device)

        # ── DiT forward (batch = n_views) ──
        dit_out = self.img_recon_dit(
            hidden_states=query_h,
            encoder_hidden_states=encoder_hs,
            timestep=t_disc,
            image_mask=ones,
            backbone_attention_mask=ones,
        )                                                          # [n_views, K, D_dit]
        next_pred = self.img_recon_patch_unembed(dit_out)          # [n_views, K, P]

        # ── MSE: predict next_obs patches from current_obs ──
        loss = F.mse_loss(next_pred, nxt_patches.detach())

        # ── Periodically save pred vs gt visualization ──
        self._img_recon_step += 1
        _freq = self.config.img_recon_save_freq
        if (_freq > 0
                and self._img_recon_step % _freq == 0
                and self._img_recon_save_dir is not None
                and (not dist.is_initialized() or dist.get_rank() == 0)):
            self._save_img_recon_vis(
                next_pred.detach(), nxt_patches.detach(), cur_patches.detach(),
                n_views, H, W, _ps, loss.item(),
            )

        return loss

    def set_img_recon_save_dir(self, output_dir: str) -> None:
        """Set the directory for saving img_recon visualizations. Called by trainer."""
        exp_name = os.path.basename(output_dir.rstrip("/"))
        self._img_recon_save_dir = os.path.join("logs", exp_name, "img_recon")
        os.makedirs(self._img_recon_save_dir, exist_ok=True)
        print(f"[ImgReconDiT] save_dir={self._img_recon_save_dir}", flush=True)

    def _save_img_recon_vis(
        self,
        pred_patches: torch.Tensor,    # [n_views, K, P]
        gt_patches: torch.Tensor,      # [n_views, K, P]
        cur_patches: torch.Tensor,     # [n_views, K, P]
        n_views: int, H: int, W: int, ps: int, loss_val: float,
    ) -> None:
        """Depatchify and save current / pred / gt images as a single figure."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        H_p, W_p = H // ps, W // ps

        def _depatchify(patches):
            # [n_views, K, P] → [n_views, H_p, W_p, ps, ps, 3] → [n_views, H, W, 3]
            p = patches.float().cpu().view(n_views, H_p, W_p, ps, ps, 3)
            # [n_views, H_p, ps, W_p, ps, 3] → [n_views, H, W, 3]
            return p.permute(0, 1, 3, 2, 4, 5).contiguous().view(n_views, H, W, 3)

        cur_imgs  = _depatchify(cur_patches)   # [n_views, H, W, 3]
        pred_imgs = _depatchify(pred_patches)
        gt_imgs   = _depatchify(gt_patches)

        # Denormalize from [-1,1] to [0,1] for display
        cur_imgs  = (cur_imgs  * 0.5 + 0.5).clamp(0, 1)
        pred_imgs = (pred_imgs * 0.5 + 0.5).clamp(0, 1)
        gt_imgs   = (gt_imgs   * 0.5 + 0.5).clamp(0, 1)

        fig, axes = plt.subplots(n_views, 3, figsize=(9, 3 * n_views))
        if n_views == 1:
            axes = axes[None, :]  # ensure 2D
        for v in range(n_views):
            axes[v, 0].imshow(cur_imgs[v].numpy())
            axes[v, 0].set_title(f"view{v} current")
            axes[v, 0].axis("off")
            axes[v, 1].imshow(pred_imgs[v].numpy())
            axes[v, 1].set_title(f"view{v} pred")
            axes[v, 1].axis("off")
            axes[v, 2].imshow(gt_imgs[v].numpy())
            axes[v, 2].set_title(f"view{v} gt")
            axes[v, 2].axis("off")

        plt.suptitle(f"step {self._img_recon_step}  |  loss = {loss_val:.4f}", fontsize=10)
        plt.tight_layout()
        save_path = os.path.join(self._img_recon_save_dir, f"step_{self._img_recon_step:06d}.png")
        plt.savefig(save_path, dpi=100, bbox_inches="tight")
        plt.close(fig)

    def forward_action(
        self,
        z: torch.Tensor,                          # [B, T_a, action_dim]  noisy action
        t: torch.Tensor,                          # [B]  continuous timestep in [0, 1]
        visual_hs: torch.Tensor,                  # [B, N_v, H_llm]  visual token hidden states
        text_hs: torch.Tensor,                    # [B, N_t, H_llm]  instruction text token hidden states
        robot_state: Optional[torch.Tensor] = None,  # [B, state_dim]  proprioceptive state
    ) -> torch.Tensor:                            # [B, T_a, action_dim]  predicted velocity
        """Predict flow-matching velocity via AlternateVLDiT, following GR00T convention.

        Encoder tokens are split into image (visual_hs) and non-image (text_hs) groups;
        AlternateVLDiT alternates cross-attention between these two groups every
        action_dit_attend_text_every blocks.

        When state conditioning is enabled (action_dit_use_state=True, set via --joints),
        robot_state is projected to a single embedding token and prepended to the action
        token sequence before the DiT.  The corresponding output slot is stripped before
        returning, so the returned tensor always has shape [B, T_a, action_dim].
        """
        B, T_a, _ = z.shape
        N_v = visual_hs.shape[1]
        N_t = text_hs.shape[1]

        # Guard: state conditioning is on but no state was provided at call time.
        if self.action_dit_use_state and robot_state is None:
            raise ValueError(
                "[forward_action] use_state=True (--joints was set) but robot_state=None "
                "was passed. Ensure the collator forwards 'joint_data' → 'robot_state' "
                "and that it is passed to forward() / generate_action()."
            )

        _dtype = next(self.action_encoder.parameters()).dtype

        # 1. D2/D3: Discretize τ ∈ [0, 0.999] → bucket index 0..N-1.
        #    GR00T uses t * N (not N-1); s=0.999 ensures τ*1000 ≤ 999 (no OOB).
        nb = self.action_dit_num_ts_buckets
        t_disc = (t * nb).long().clamp(0, nb - 1)  # [B]
        assert t_disc.min() >= 0 and t_disc.max() < nb, (
            f"[forward_action] t_disc out of range: min={t_disc.min().item()} "
            f"max={t_disc.max().item()} expected [0, {nb - 1}]"
        )

        # 2. D4: ActionEncoder — lifts noisy action to D_dit space with sinusoidal τ injection.
        #    [B, T_a, action_dim] → [B, T_a, D_dit]
        action_hidden = self.action_encoder(z.to(_dtype), t_disc)

        # 3. D9: Learned position embedding on action tokens (GR00T add_pos_embed).
        #    Added before state concat so state token gets no positional embedding.
        if self.action_pos_embed is not None:
            pos_ids = torch.arange(T_a, device=z.device)
            action_hidden = action_hidden + self.action_pos_embed(pos_ids).unsqueeze(0)

        # 4. D7: State conditioning + state dropout (GR00T pattern).
        #    state_feat: [B, 1, D_dit]; prepended to action tokens → [B, 1+T_a, D_dit].
        if self.action_dit_use_state:
            state_feat = self.state_encoder(robot_state.to(_dtype)).unsqueeze(1)  # [B, 1, D_dit]
            if self.training and self.state_dropout_prob > 0:
                do_drop = (
                    torch.rand(B, device=state_feat.device) < self.state_dropout_prob
                )
                do_drop = do_drop[:, None, None].to(state_feat.dtype)
                state_feat = state_feat * (1 - do_drop) + self.state_mask_token * do_drop
            action_hidden = torch.cat([state_feat, action_hidden], dim=1)  # [B, 1+T_a, D_dit]

        # 5. D10: VLLN — LayerNorm on VL encoder hidden states before DiT cross-attention
        #    (GR00T vlln, stabilises key/value magnitudes when backbone is frozen).
        #    When image_only_cross_attn=True, skip text tokens entirely to save compute.
        if self.action_dit.image_only_cross_attn:
            encoder_hs         = self.vl_layer_norm(visual_hs.to(_dtype))          # [B, N_v, H_llm]
            image_mask         = torch.ones (B, N_v, dtype=torch.bool, device=z.device)
            backbone_attn_mask = torch.ones (B, N_v, dtype=torch.bool, device=z.device)
        else:
            encoder_hs = torch.cat([visual_hs, text_hs], dim=1)                    # [B, N_v+N_t, H_llm]
            encoder_hs = self.vl_layer_norm(encoder_hs.to(_dtype))
            # 6. image_mask: True = visual token, False = text/instruction token  [B, N_v+N_t]
            #    AlternateVLDiT alternates cross-attention between these two groups.
            image_mask = torch.cat([
                torch.ones (B, N_v, dtype=torch.bool, device=z.device),
                torch.zeros(B, N_t, dtype=torch.bool, device=z.device),
            ], dim=1)
            backbone_attn_mask = torch.ones(B, N_v + N_t, dtype=torch.bool, device=z.device)

        # 7. Run AlternateVLDiT  → [B, (1+)T_a, D_dit]
        dit_out = self.action_dit(
            hidden_states=action_hidden,
            encoder_hidden_states=encoder_hs,
            timestep=t_disc,
            image_mask=image_mask,
            backbone_attention_mask=backbone_attn_mask,
        )

        # 8. Strip the prepended state slot to recover [B, T_a, D_dit].
        if self.action_dit_use_state:
            dit_out = dit_out[:, 1:]  # [B, T_a, D_dit]

        # 9. D5: Action decoder MLP maps DiT latent → velocity in action_dim space.
        #    [B, T_a, D_dit] → [B, T_a, action_dim]
        velo_pred = self.action_decoder(dit_out)

        return velo_pred

    def generate_action(self, hidden_states, token_ids, sample_steps=20, frames=8,
                        action_dim=7, robot_state: Optional[torch.Tensor] = None):
        """Euler integration for flow-matching action generation (GR00T ascending convention).
        Starts from pure noise (tau=0) and integrates to tau=1 (clean action).

        Args:
            hidden_states:  [B, S, H] last-layer hidden states (pre-computed).
            token_ids:      [B, S] corresponding token IDs for visual/text extraction.
            sample_steps:   Number of Euler steps.
            frames:         Number of action frames to predict.
            action_dim:     Continuous action dimension.
            robot_state:    [B, state_dim] proprioceptive state; required when state_dim > 0.
        """
        batch_size = hidden_states.shape[0]
        device = hidden_states.device
        dtype = hidden_states.dtype

        # Extract visual and text token hidden states for DiT cross-attention condition
        # RuntimeError raised automatically if marker tokens are absent
        visual_hs, text_hs = self._extract_map_tokens(hidden_states, token_ids)

        # Start from pure noise (tau=0 in GR00T ascending convention)
        z = torch.randn((batch_size, frames, action_dim), dtype=dtype, device=device)
        dt = 1.0 / sample_steps

        for i in range(sample_steps):                                   # i = 0, 1, ..., N-1
            t_cont = i / float(sample_steps)                            # 0.0, 1/N, ..., (N-1)/N
            t = torch.full((batch_size,), t_cont, dtype=dtype, device=device)

            velo_pred = self.forward_action(z, t, visual_hs, text_hs, robot_state=robot_state)

            z = z + dt * velo_pred                                      # ascending Euler (GR00T)

        return z

    def generate_action_xpred(
        self,
        hidden_states: torch.Tensor,
        token_ids: torch.Tensor,
        frames: int = 8,
        action_dim: int = 7,
        sample_steps: int = 1,
        robot_state: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """X-prediction inference: model predicts x₀ from noisy input at each step.

        With sample_steps=1 (default): single forward from pure noise (τ=0) → x̂₀.
        With sample_steps>1: ascending Euler loop deriving velocity from x̂₀ at each step:
            v_t = (x̂₀ - x_t) / max(1 - τ_t, 1e-6)
            x_{t+1} = x_t + dt * v_t

        Args:
            hidden_states:  [B, S, H] last-layer hidden states (pre-computed).
            token_ids:      [B, S] corresponding token IDs for visual/text extraction.
            frames:         Number of action frames to predict.
            action_dim:     Continuous action dimension.
            sample_steps:   Euler steps (1 = single-step, >1 = iterative refinement).
            robot_state:    [B, state_dim] proprioceptive state; required when state_dim > 0.
        """
        batch_size = hidden_states.shape[0]
        device = hidden_states.device
        dtype = hidden_states.dtype

        visual_hs, text_hs = self._extract_map_tokens(hidden_states, token_ids)

        # Start from pure noise (τ=0 in GR00T ascending convention)
        z = torch.randn((batch_size, frames, action_dim), dtype=dtype, device=device)

        if sample_steps == 1:
            # Single-step: τ=0, predict x₀ directly from pure noise.
            t = torch.zeros(batch_size, dtype=dtype, device=device)
            return self.forward_action(z, t, visual_hs, text_hs, robot_state=robot_state)

        dt = 1.0 / sample_steps
        for i in range(sample_steps):
            t_cont = i / float(sample_steps)                            # 0.0, 1/N, ..., (N-1)/N
            t = torch.full((batch_size,), t_cont, dtype=dtype, device=device)

            x0_pred = self.forward_action(z, t, visual_hs, text_hs, robot_state=robot_state)

            # Derive velocity from x₀ prediction: v = (x̂₀ - x_t) / (1 - τ)
            velo = (x0_pred - z) / max(1.0 - t_cont, 1e-6)
            z = z + dt * velo                                           # ascending Euler (GR00T)

        return z

    def forward_action_reg(
        self,
        T_a: int,
        visual_hs: torch.Tensor,                  # [B, N_v, H_llm]
        text_hs: torch.Tensor,                    # [B, N_t, H_llm]
        robot_state: Optional[torch.Tensor] = None,  # [B, state_dim]
    ) -> torch.Tensor:                            # [B, T_a, action_dim]  values in (-1, 1)
        """Direct-regression forward: learnable per-frame query input, t=0 dummy, tanh decoder.

        Maximally reuses the flow_matching forward_action body (steps 3–8 are identical).
        Step 1 (discretize tau) is replaced by t_dummy=0; step 2 (ActionEncoder + noisy z)
        is replaced by learnable_action_embed.
        """
        B = visual_hs.shape[0]
        N_v = visual_hs.shape[1]
        N_t = text_hs.shape[1]

        if self.action_dit_use_state and robot_state is None:
            raise ValueError(
                "[forward_action_reg] robot_state required when use_state=True. "
                "Ensure 'joint_data' is forwarded to robot_state."
            )

        _dtype = next(self.action_decoder_reg.parameters()).dtype

        # Step 1 (reg): t_dummy=0 so AdaNorm still receives a valid timestep embedding.
        t_dummy = torch.zeros(B, dtype=torch.long, device=visual_hs.device)

        # Step 2 (reg): Learnable per-frame query — replaces ActionEncoder + noisy action.
        pos_ids = torch.arange(T_a, device=visual_hs.device)
        action_hidden = self.learnable_action_embed(pos_ids).unsqueeze(0).expand(B, -1, -1).to(_dtype)

        # Step 3 (same as forward_action): Learned position embedding on action tokens.
        if self.action_pos_embed is not None:
            action_hidden = action_hidden + self.action_pos_embed(pos_ids).unsqueeze(0)

        # Step 4 (same as forward_action): State conditioning + state dropout.
        if self.action_dit_use_state:
            state_feat = self.state_encoder(robot_state.to(_dtype)).unsqueeze(1)  # [B, 1, D_dit]
            if self.training and self.state_dropout_prob > 0:
                do_drop = (torch.rand(B, device=state_feat.device) < self.state_dropout_prob)
                do_drop = do_drop[:, None, None].to(state_feat.dtype)
                state_feat = state_feat * (1 - do_drop) + self.state_mask_token * do_drop
            action_hidden = torch.cat([state_feat, action_hidden], dim=1)  # [B, 1+T_a, D_dit]

        # Step 5 (same as forward_action): VLLN on encoder hidden states.
        # When image_only_cross_attn=True, skip text tokens entirely to save compute.
        if self.action_dit.image_only_cross_attn:
            encoder_hs         = self.vl_layer_norm(visual_hs.to(_dtype))              # [B, N_v, H_llm]
            image_mask         = torch.ones (B, N_v, dtype=torch.bool, device=visual_hs.device)
            backbone_attn_mask = torch.ones (B, N_v, dtype=torch.bool, device=visual_hs.device)
        else:
            # Step 5 (same as forward_action): VLLN on encoder hidden states.
            encoder_hs = torch.cat([visual_hs, text_hs], dim=1)                        # [B, N_v+N_t, H_llm]
            encoder_hs = self.vl_layer_norm(encoder_hs.to(_dtype))
            # Step 6 (same as forward_action): image_mask + backbone_attn_mask.
            image_mask = torch.cat([
                torch.ones (B, N_v, dtype=torch.bool, device=visual_hs.device),
                torch.zeros(B, N_t, dtype=torch.bool, device=visual_hs.device),
            ], dim=1)
            backbone_attn_mask = torch.ones(B, N_v + N_t, dtype=torch.bool, device=visual_hs.device)

        # Step 7 (same as forward_action): Run AlternateVLDiT.
        dit_out = self.action_dit(
            hidden_states=action_hidden,
            encoder_hidden_states=encoder_hs,
            timestep=t_dummy,
            image_mask=image_mask,
            backbone_attention_mask=backbone_attn_mask,
        )

        # Step 8 (same as forward_action): Strip state slot.
        if self.action_dit_use_state:
            dit_out = dit_out[:, 1:]  # [B, T_a, D_dit]

        # Step 9 (reg): Tanh decoder — maps D_dit → action_dim with outputs in (-1, 1).
        return self.action_decoder_reg(dit_out)  # [B, T_a, action_dim]

    def generate_action_reg(
        self,
        hidden_states: torch.Tensor,
        token_ids: torch.Tensor,
        frames: int = 8,
        robot_state: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Direct-regression inference: single DiT forward, no Euler integration."""
        visual_hs, text_hs = self._extract_map_tokens(hidden_states, token_ids)
        return self.forward_action_reg(frames, visual_hs, text_hs, robot_state=robot_state)

    def _fuse_multilayer_hidden_states(
        self,
        all_hidden_states: tuple,   # Tuple from Emu3Model.forward(output_hidden_states=True)
        input_ids: torch.Tensor,    # [B, S]
    ):
        """Fuse hidden states from multiple LLM layers, then extract visual/text tokens.

        all_hidden_states layout (from Emu3Model):
            [0]   : embedding output  [B, S, H]
            [k+1] : output of layer k [B, S, H]  (0-based k)
        For a 32-layer model, all_hidden_states has 33 elements.

        self.action_expert_layers must be not-None with K>1 (asserted in __init__).
        Selected layers are concatenated along the feature dim and projected back to H.

        Returns:
            visual_hs: [B, N_v, H]
            text_hs:   [B, N_t, H]
        """
        # +1 to skip embedding output (index 0)
        selected = [all_hidden_states[idx + 1] for idx in self.action_expert_layers]
        # K > 1 guaranteed by assert in __init__; hidden_states_fusion is always valid here
        fused = self.hidden_states_fusion(torch.cat(selected, dim=-1))  # [B, S, H]
        return self._extract_map_tokens(fused, input_ids)

    def _assemble_generate_hidden_states(
        self,
        generate_hs,   # outputs.hidden_states from model.generate(); List[Tuple[Tensor,...]]
    ) -> torch.Tensor:
        """Reconstruct full-sequence fused hidden states from generate() per-step output.

        HuggingFace generate() with output_hidden_states=True yields:
            generate_hs[step]        — tuple of length num_layers+1, one per generation step
            generate_hs[step][0]     — embedding output for this step
            generate_hs[step][k+1]  — output of layer k for this step

            step=0 (prefill):  shape [B, input_len+1, H]
            step>0 (decode):   shape [B, 1, H]  (KV cache active, 1 token per step)

        Concatenating across steps → [B, input_len+1 + (n_new-1), H] = [B, total_seq_len, H]

        When action_expert_layers is None: uses last layer ([-1]) — old default behavior.
        When action_expert_layers is set (K>1): extracts K layers, concatenates, projects.

        Returns:
            fused_hs: [B, total_seq_len, H]
        """
        n_steps = len(generate_hs)
        if self.action_expert_layers is None:
            # Default path: last layer only ([-1] = final normalized layer output)
            return torch.cat([generate_hs[step][-1] for step in range(n_steps)], dim=1)
        # Multi-layer path (K > 1 guaranteed by assert in __init__)
        selected = []
        for idx in self.action_expert_layers:
            # +1 to skip embedding output (same convention as _fuse_multilayer_hidden_states)
            layer_parts = [generate_hs[step][idx + 1] for step in range(n_steps)]
            selected.append(torch.cat(layer_parts, dim=1))  # [B, total_seq_len, H]
        return self.hidden_states_fusion(torch.cat(selected, dim=-1))  # [B, total_seq_len, H]

    def _extract_map_tokens(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
    ):
        """Extract visual_hs and text_hs for DiT conditioning.

        Requires <boi_text> (boi_text_token_id), <boi_obs> (boi_obs_token_id), and
        <eoa_obs> (eoa_obs_token_id) to be present in input_ids. These are injected
        at prompt construction time in train/datasets.py and model_wrapper_emu.py.

        Returns:
            visual_hs: [1, N_v, H]  agent-obs first-frame visual token hidden states
            text_hs:   [1, N_t, H]  instruction text token hidden states
        Raises:
            RuntimeError if any required marker token is absent.
        """
        ids = input_ids[0]  # [S]

        boi_obs_locs  = (ids == self.config.boi_obs_token_id).nonzero(as_tuple=True)[0]
        eoa_obs_locs  = (ids == self.config.eoa_obs_token_id).nonzero(as_tuple=True)[0]
        boi_text_locs = (ids == self.config.boi_text_token_id).nonzero(as_tuple=True)[0]

        if boi_obs_locs.numel() == 0 or eoa_obs_locs.numel() == 0:
            raise RuntimeError(
                f"[_extract_map_tokens] boi_obs_token (id={self.config.boi_obs_token_id}) "
                f"or eoa_obs_token (id={self.config.eoa_obs_token_id}) not found in input_ids. "
                "These must be injected at prompt construction time."
            )
        if boi_text_locs.numel() == 0:
            raise RuntimeError(
                f"[_extract_map_tokens] boi_text_token (id={self.config.boi_text_token_id}) "
                "not found in input_ids. Must be injected at prompt construction time."
            )

        obs_start = boi_obs_locs[-1].item() + 1
        obs_end   = eoa_obs_locs[-1].item()   # exclusive
        bov, eov  = self.config.bov_token_id, self.config.eov_token_id
        vis_mask  = (ids >= bov) & (ids <= eov)
        # When next_special=True, next_obs positions hold next_obs_token_id (an EXTRAS
        # token below bov=151854) instead of actual visual tokens. Include them so
        # visual_hs always covers the full obs span (current + next, 2K tokens)
        # regardless of next_special mode — consistent with normal lagged mode where
        # both frames are actual visual tokens in [bov, eov].
        vis_mask |= (ids == self.config.next_obs_token_id)
        vis_mask[:obs_start] = False
        vis_mask[obs_end:]   = False
        visual_hs = hidden_states[:, vis_mask.nonzero(as_tuple=True)[0], :]  # [1, N_v, H]

        # text_hs: instruction tokens between <boi_text> and <eoi_text>.
        # <eoi_text> is always inserted (even without joints) so state tokens are excluded.
        eoi_text_locs = (ids == self.config.eoi_text_token_id).nonzero(as_tuple=True)[0]
        if eoi_text_locs.numel() == 0:
            raise RuntimeError(
                f"[_extract_map_tokens] eoi_text_token (id={self.config.eoi_text_token_id}) "
                "not found in input_ids. Must be injected at prompt construction time."
            )
        text_start = boi_text_locs[-1].item() + 1
        text_end   = eoi_text_locs[-1].item()   # exclusive
        assert text_start < text_end, (
            f"[_extract_map_tokens] empty text span: text_start={text_start} >= text_end={text_end}"
        )
        text_hs = hidden_states[:, text_start:text_end, :]  # [1, N_t, H]
        return visual_hs, text_hs

    def generate_action_map(
        self,
        hidden_states: torch.Tensor,
        token_ids: torch.Tensor,
    ) -> torch.Tensor:
        """One-step MAP action decoding (no Euler integration).

        Args:
            hidden_states: [B, S, H] — last-layer hidden states from the backbone.
            token_ids:     [B, S]    — corresponding input token IDs.

        Returns:
            pred_action: [B, action_frames, action_dim]
        """
        visual_hs, text_hs = self._extract_map_tokens(hidden_states, token_ids)
        # RuntimeError raised automatically if any marker token is absent
        return self.map_action_decoder(text_hs, visual_hs)

