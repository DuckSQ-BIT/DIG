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
# Modified for DIG from UniVLA's Emu3 configuration to configure the action
# expert, robot state, feature fusion and reference video settings.
""" Emu3 model configuration"""

from typing import List, Optional

from transformers.configuration_utils import PretrainedConfig
from transformers.utils import logging


logger = logging.get_logger(__name__)

EMU3_PRETRAINED_CONFIG_ARCHIVE_MAP = {}


class Emu3Config(PretrainedConfig):
    r"""
    This is the configuration class to store the configuration of a [`Emu3Model`]. It is used to instantiate an Emu3
    model according to the specified arguments, defining the model architecture. Instantiating a configuration with the
    defaults will yield a similar configuration to that of the Emu3-8B.

    Configuration objects inherit from [`PretrainedConfig`] and can be used to control the model outputs. Read the
    documentation from [`PretrainedConfig`] for more information.


    Args:
        vocab_size (`int`, *optional*, defaults to 184622):
            Vocabulary size of the Emu3 model. Defines the number of different tokens that can be represented by the
            `inputs_ids` passed when calling [`Emu3Model`]
        hidden_size (`int`, *optional*, defaults to 4096):
            Dimension of the hidden representations.
        intermediate_size (`int`, *optional*, defaults to 14336):
            Dimension of the MLP representations.
        num_hidden_layers (`int`, *optional*, defaults to 32):
            Number of hidden layers in the Transformer decoder.
        num_attention_heads (`int`, *optional*, defaults to 32):
            Number of attention heads for each attention layer in the Transformer decoder.
        num_key_value_heads (`int`, *optional*, defaults to 8):
            This is the number of key_value heads that should be used to implement Grouped Query Attention. If
            `num_key_value_heads=num_attention_heads`, the model will use Multi Head Attention (MHA), if
            `num_key_value_heads=1 the model will use Multi Query Attention (MQA) otherwise GQA is used. When
            converting a multi-head checkpoint to a GQA checkpoint, each group key and value head should be constructed
            by meanpooling all the original heads within that group. For more details checkout [this
            paper](https://arxiv.org/pdf/2305.13245.pdf). If it is not specified, will default to
            `num_attention_heads`.
        hidden_act (`str` or `function`, *optional*, defaults to `"silu"`):
            The non-linear activation function (function or string) in the decoder.
        max_position_embeddings (`int`, *optional*, defaults to 9216):
            The maximum sequence length that this model might ever be used with. Emu supports up to 9216 tokens,
        initializer_range (`float`, *optional*, defaults to 0.02):
            The standard deviation of the truncated_normal_initializer for initializing all weight matrices.
        rms_norm_eps (`float`, *optional*, defaults to 1e-05):
            The epsilon used by the rms normalization layers.
        use_cache (`bool`, *optional*, defaults to `True`):
            Whether or not the model should return the last key/values attentions (not used by all models). Only
            relevant if `config.is_decoder=True`.
        pad_token_id (`int`, *optional*, 151643):
            Padding token id.
        bos_token_id (`int`, *optional*, defaults to 151849):
            Beginning of stream token id.
        eos_token_id (`int`, *optional*, defaults to 151850):
            End of stream token id.
        img_token_id (`int`, *optional*, defaults to 151851):
            image token id.
        boi_token_id (`int`, *optional*, defaults to 151852):
            Beginning of image token id.
        eoi_token_id (`int`, *optional*, defaults to 151853):
            End of image token id.
        eol_token_id (`int`, *optional*, defaults to 151846):
            End of line token id.
        eof_token_id (`int`, *optional*, defaults to 151847):
            End of line token id.
        image_area (`int`, *optional*, defaults to 720 * 720)
            generated image area (image area used in training)
        pretraining_tp (`int`, *optional*, defaults to 1):
            Experimental feature. Tensor parallelism rank used during pretraining. Please refer to [this
            document](https://huggingface.co/docs/transformers/parallelism) to understand more about it. This value is
            necessary to ensure exact reproducibility of the pretraining results. Please refer to [this
            issue](https://github.com/pytorch/pytorch/issues/76232).
        tie_word_embeddings (`bool`, *optional*, defaults to `False`):
            Whether to tie weight embeddings
        rope_theta (`float`, *optional*, defaults to 1_000_000.0):
            The base period of the RoPE embeddings.
        rope_scaling (`Dict`, *optional*):
            Dictionary containing the scaling configuration for the RoPE embeddings. Currently supports two scaling
            strategies: linear and dynamic. Their scaling factor must be a float greater than 1. The expected format is
            `{"type": strategy name, "factor": scaling factor}`. When using this flag, don't update
            `max_position_embeddings` to the expected new maximum. See the following thread for more information on how
            these scaling strategies behave:
            https://www.reddit.com/r/LocalLLaMA/comments/14mrgpr/dynamically_scaled_rope_further_increases/. This is an
            experimental feature, subject to breaking API changes in future versions.
        attention_dropout (`float`, *optional*, defaults to 0.1):
            The dropout ratio for the attention probabilities.

    ```python
    >>> from transformers import Emu3Model, Emu3Config

    >>> # Initializing a Emu3-8b style configuration
    >>> configuration = Emu3Config()

    >>> # Initializing a model from the Emu3-8b style configuration
    >>> model = Emu3Model(configuration)

    >>> # Accessing the model configuration
    >>> configuration = model.config
    ```"""

    model_type = "Emu3"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        vocab_size: int = 184622,
        hidden_size: int = 4096,
        intermediate_size: int = 14336,
        num_hidden_layers: int = 32,
        num_attention_heads: int = 32,
        num_key_value_heads: Optional[int] = 8,
        hidden_act: str = "silu",
        max_position_embeddings: int = 9216,
        initializer_range: float = 0.02,
        rms_norm_eps: float = 1e-5,
        use_cache: bool = True,
        pad_token_id: int = 151643,
        bos_token_id: int = 151849,
        eos_token_id: int = 151850,
        img_token_id: int = 151851,
        boi_token_id: int = 151852,
        eoi_token_id: int = 151853,
        eol_token_id: int = 151846,
        eof_token_id: int = 151847,
        image_area: int = 720 * 720, 
        pretraining_tp: int = 1,
        tie_word_embeddings: bool = False,
        rope_theta: float = 1000000.0,
        rope_scaling: Optional = None,
        attention_dropout: float = 0.1,
        qkv_bias: bool = False,
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.max_position_embeddings = max_position_embeddings
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads

        # for backward compatibility
        if num_key_value_heads is None:
            num_key_value_heads = num_attention_heads

        self.num_key_value_heads = num_key_value_heads
        self.hidden_act = hidden_act
        self.initializer_range = initializer_range
        self.rms_norm_eps = rms_norm_eps
        self.pretraining_tp = pretraining_tp
        self.use_cache = use_cache
        self.rope_theta = rope_theta
        self.rope_scaling = rope_scaling
        self._rope_scaling_validation()
        self.attention_dropout = attention_dropout

        self.img_token_id = img_token_id
        self.boi_token_id = boi_token_id
        self.eoi_token_id = eoi_token_id
        self.eol_token_id = eol_token_id
        self.eof_token_id = eof_token_id
        self.image_area = image_area
        self.qkv_bias = qkv_bias

        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )

    def _rope_scaling_validation(self):
        """
        Validate the `rope_scaling` configuration.
        """
        if self.rope_scaling is None:
            return

        if not isinstance(self.rope_scaling, dict) or len(self.rope_scaling) != 2:
            raise ValueError(
                "`rope_scaling` must be a dictionary with with two fields, `type` and `factor`, "
                f"got {self.rope_scaling}"
            )
        rope_scaling_type = self.rope_scaling.get("type", None)
        rope_scaling_factor = self.rope_scaling.get("factor", None)
        if rope_scaling_type is None or rope_scaling_type not in ["linear", "dynamic"]:
            raise ValueError(
                f"`rope_scaling`'s type field must be one of ['linear', 'dynamic'], got {rope_scaling_type}"
            )
        if rope_scaling_factor is None or not isinstance(rope_scaling_factor, float) or rope_scaling_factor <= 1.0:
            raise ValueError(f"`rope_scaling`'s factor field must be a float > 1, got {rope_scaling_factor}")

class Emu3MoEConfig(PretrainedConfig):
    r"""
    This is the configuration class to store the configuration of a [`Emu3Model`]. It is used to instantiate an Emu3
    model according to the specified arguments, defining the model architecture. Instantiating a configuration with the
    defaults will yield a similar configuration to that of the Emu3-8B.

    Configuration objects inherit from [`PretrainedConfig`] and can be used to control the model outputs. Read the
    documentation from [`PretrainedConfig`] for more information.


    Args:
        vocab_size (`int`, *optional*, defaults to 184622):
            Vocabulary size of the Emu3 model. Defines the number of different tokens that can be represented by the
            `inputs_ids` passed when calling [`Emu3Model`]
        hidden_size (`int`, *optional*, defaults to 4096):
            Dimension of the hidden representations.
        intermediate_size (`int`, *optional*, defaults to 14336):
            Dimension of the MLP representations.
        num_hidden_layers (`int`, *optional*, defaults to 32):
            Number of hidden layers in the Transformer decoder.
        num_attention_heads (`int`, *optional*, defaults to 32):
            Number of attention heads for each attention layer in the Transformer decoder.
        num_key_value_heads (`int`, *optional*, defaults to 8):
            This is the number of key_value heads that should be used to implement Grouped Query Attention. If
            `num_key_value_heads=num_attention_heads`, the model will use Multi Head Attention (MHA), if
            `num_key_value_heads=1 the model will use Multi Query Attention (MQA) otherwise GQA is used. When
            converting a multi-head checkpoint to a GQA checkpoint, each group key and value head should be constructed
            by meanpooling all the original heads within that group. For more details checkout [this
            paper](https://arxiv.org/pdf/2305.13245.pdf). If it is not specified, will default to
            `num_attention_heads`.
        hidden_act (`str` or `function`, *optional*, defaults to `"silu"`):
            The non-linear activation function (function or string) in the decoder.
        max_position_embeddings (`int`, *optional*, defaults to 9216):
            The maximum sequence length that this model might ever be used with. Emu supports up to 9216 tokens,
        initializer_range (`float`, *optional*, defaults to 0.02):
            The standard deviation of the truncated_normal_initializer for initializing all weight matrices.
        rms_norm_eps (`float`, *optional*, defaults to 1e-05):
            The epsilon used by the rms normalization layers.
        use_cache (`bool`, *optional*, defaults to `True`):
            Whether or not the model should return the last key/values attentions (not used by all models). Only
            relevant if `config.is_decoder=True`.
        pad_token_id (`int`, *optional*, 151643):
            Padding token id.
        bos_token_id (`int`, *optional*, defaults to 151849):
            Beginning of stream token id.
        eos_token_id (`int`, *optional*, defaults to 151850):
            End of stream token id.
        img_token_id (`int`, *optional*, defaults to 151851):
            image token id.
        boi_token_id (`int`, *optional*, defaults to 151852):
            Beginning of image token id.
        eoi_token_id (`int`, *optional*, defaults to 151853):
            End of image token id.
        eol_token_id (`int`, *optional*, defaults to 151846):
            End of line token id.
        eof_token_id (`int`, *optional*, defaults to 151847):
            End of line token id.
        image_area (`int`, *optional*, defaults to 720 * 720)
            generated image area (image area used in training)
        pretraining_tp (`int`, *optional*, defaults to 1):
            Experimental feature. Tensor parallelism rank used during pretraining. Please refer to [this
            document](https://huggingface.co/docs/transformers/parallelism) to understand more about it. This value is
            necessary to ensure exact reproducibility of the pretraining results. Please refer to [this
            issue](https://github.com/pytorch/pytorch/issues/76232).
        tie_word_embeddings (`bool`, *optional*, defaults to `False`):
            Whether to tie weight embeddings
        rope_theta (`float`, *optional*, defaults to 1_000_000.0):
            The base period of the RoPE embeddings.
        rope_scaling (`Dict`, *optional*):
            Dictionary containing the scaling configuration for the RoPE embeddings. Currently supports two scaling
            strategies: linear and dynamic. Their scaling factor must be a float greater than 1. The expected format is
            `{"type": strategy name, "factor": scaling factor}`. When using this flag, don't update
            `max_position_embeddings` to the expected new maximum. See the following thread for more information on how
            these scaling strategies behave:
            https://www.reddit.com/r/LocalLLaMA/comments/14mrgpr/dynamically_scaled_rope_further_increases/. This is an
            experimental feature, subject to breaking API changes in future versions.
        attention_dropout (`float`, *optional*, defaults to 0.1):
            The dropout ratio for the attention probabilities.

    ```python
    >>> from transformers import Emu3Model, Emu3Config

    >>> # Initializing a Emu3-8b style configuration
    >>> configuration = Emu3Config()

    >>> # Initializing a model from the Emu3-8b style configuration
    >>> model = Emu3Model(configuration)

    >>> # Accessing the model configuration
    >>> configuration = model.config
    ```"""

    model_type = "Emu3"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        vocab_size: int = 184622,
        hidden_size: int = 4096,
        intermediate_size: int = 14336,
        num_hidden_layers: int = 32,
        num_attention_heads: int = 32,
        num_key_value_heads: Optional[int] = 8,
        hidden_act: str = "silu",
        max_position_embeddings: int = 9216,
        initializer_range: float = 0.02,
        rms_norm_eps: float = 1e-5,
        use_cache: bool = True,
        pad_token_id: int = 151643,
        bos_token_id: int = 151849,
        eos_token_id: int = 151850,
        img_token_id: int = 151851,
        boi_token_id: int = 151852,
        eoi_token_id: int = 151853,
        eol_token_id: int = 151846,
        eof_token_id: int = 151847,
        boa_token_id: int = 151844,
        image_area: int = 720 * 720, 
        pretraining_tp: int = 1,
        tie_word_embeddings: bool = False,
        rope_theta: float = 1000000.0,
        rope_scaling: Optional = None,
        attention_dropout: float = 0.1,
        action_experts: bool = False,
        action_dim: int = 7,
        vision_loss_weight: float = 1.0,
        eov_token_id: int = 184621,
        bov_token_id: int = 151854,
        qkv_bias: bool = False,
        enable_attn_logging: bool = False,
        # Flow-matching MAP condition parameters (legacy)
        fm_n_latents: int = 1,
        # AlternateVLDiT action expert parameters (GR00T-aligned defaults)
        action_dit_num_layers: int = 16,
        action_dit_num_heads: int = 16,
        action_dit_head_dim: int = 64,
        action_dit_num_ts_buckets: int = 1000,
        action_dit_attend_text_every: int = 2,
        action_dit_image_only_cross_attn: bool = False,
        # Proprioceptive state conditioning for action DiT.
        # use_state: mirrors --joints from bash / DataArguments; explicitly controls whether
        #   state conditioning is active (does NOT infer from state_dim > 0).
        # state_dim: dimension of the robot state vector; MUST be > 0 when use_state=True.
        # Both are written by train_moe.py and persisted in config.json.
        use_state: bool = False,
        state_dim: int = 0,
        # GR00T-aligned state dropout: replaces state token with mask_token at this probability.
        # 0.0 = disabled (backward compatible).
        state_dropout_prob: float = 0.0,
        # GR00T-aligned VL layer norm applied to encoder_hidden_states before DiT cross-attention.
        action_dit_use_vlln: bool = True,
        # GR00T-aligned learned position embedding added to action tokens before DiT.
        # When True, DiT internal sinusoidal PE is disabled.
        action_dit_add_pos_embed: bool = True,
        # When True, rotation action fields (follow_*_rotation) are converted from ZYX Euler
        # [roll, pitch, yaw] to 6D rotation (first two columns of SO(3) matrix) during data
        # loading. 6D values are naturally in [-1, 1] and require no normalization.
        # action_dim must be updated accordingly (e.g. 14 → 20 for dual-arm).
        use_6d_rotation: bool = False,
        # When True, actions are relative (local-frame T_rel + axis-angle v_rel)
        # rather than absolute poses. Normalisation uses '_relative'-suffixed keys
        # from the mapping JSON, scaled by action_downsample_factor.
        use_relative_action: bool = False,
        # When True, training prepends per-frame indicator words into predict_prefix; persisted
        # so eval can match. Inference uses fixed "positive " (see model_wrapper_emu).
        use_indicator_prompt: bool = False,
        # Per-dataset temporal stride applied during training (same dict as
        # datasets.py Emu3SFTDataset.action_downsample_factor). Persisted in
        # config.json so eval can reproduce the same norm scaling.
        action_downsample_factor: Optional[dict] = None,
        # Per-dataset action horizon (same keys/values as Emu3SFTDataset.dataset_fps).
        # Written at train time from the dataset instance; eval uses for predict_action_frames.
        dataset_fps: Optional[dict] = None,
        # Action expert type dispatching training loss and inference path.
        # "flow_matching" (default): velocity prediction — target = action - noise.
        # "x_prediction": x₀ prediction — same noisy input as flow_matching but
        #     target = clean action; inference via single-step or multi-step Euler
        #     deriving velocity as v = (x̂₀ - x_t) / max(1 - τ, 1e-6).
        # "reg": direct deterministic regression via learnable query embedding +
        #     tanh decoder (no noise, no timestep).
        action_expert_type: str = "flow_matching",
        # When True, training prepends "action step: N" text before each [BOA] token,
        # letting the LLM learn to generate the action horizon at inference time.
        # Used with align_video where N = action_frames_per_step[i] varies per sample.
        encode_action_horizon: bool = False,
        # Token sequence assembly order: "aligned" (action tokens follow their conditioning
        # frame in the same step) or "lagged" (action tokens are offset by one step).
        # Persisted in config.json so eval wrappers can read it without manual --predict_type.
        sequence_order: str = "aligned",
        # Multi-layer hidden state fusion for action expert conditioning.
        # None (default) = use only the last LLM layer hidden states (old behavior).
        # List[int] with len > 1 = 0-based layer indices to extract, concat, and project
        # via hidden_states_fusion Linear(H*K → H) before _extract_map_tokens.
        # Example: [10, 21, 31] for 1/3, 2/3, last layer of a 32-layer model.
        # Persisted in config.json and auto-loaded by from_pretrained().
        action_expert_layers: Optional[List[int]] = None,
        # 新增：vision tokenizer 配置
        enable_vision_tokenizer: bool = False,
        vision_tokenizer_path: Optional[str] = None,
        vision_placeholder_token_id: Optional[int] = None,
        visual_token_pattern: str = '<|visual token {token_id:0>6d}|>',
        # Pixel-space image reconstruction DiT on next_obs (auxiliary loss, no VQ).
        enable_img_reconstruction: bool = False,
        img_recon_loss_weight: float = 1.0,
        img_recon_patch_size: int = 8,
        img_recon_dit_num_layers: int = 4,
        img_recon_dit_num_heads: int = 8,
        img_recon_dit_head_dim: int = 64,
        img_recon_save_freq: int = 100,
        # next_special mode: replace next_obs visual tokens in input_ids at training time
        # so inference can skip visual token generation entirely.
        # None = disabled (default, backward compat).
        # "special" = replace with next_obs_token_id (K identical special tokens, original behavior).
        # "current" = replace with current_obs visual tokens (position-matched delta prediction).
        next_special: Optional[str] = None,
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.max_position_embeddings = max_position_embeddings
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads

        # for backward compatibility
        if num_key_value_heads is None:
            num_key_value_heads = num_attention_heads

        self.num_key_value_heads = num_key_value_heads
        self.hidden_act = hidden_act
        self.initializer_range = initializer_range
        self.rms_norm_eps = rms_norm_eps
        self.pretraining_tp = pretraining_tp
        self.use_cache = use_cache
        self.rope_theta = rope_theta
        self.rope_scaling = rope_scaling
        self._rope_scaling_validation()
        self.attention_dropout = attention_dropout

        self.img_token_id = img_token_id
        self.boi_token_id = boi_token_id
        self.eoi_token_id = eoi_token_id
        self.eol_token_id = eol_token_id
        self.eof_token_id = eof_token_id
        self.image_area = image_area

        self.action_experts = action_experts
        self.action_dim = action_dim
        self.boa_token_id = boa_token_id
        self.vision_loss_weight = vision_loss_weight
        self.eov_token_id = eov_token_id
        self.bov_token_id = bov_token_id
        self.qkv_bias = qkv_bias
        self.enable_attn_logging = enable_attn_logging
        self.fm_n_latents = fm_n_latents
        self.action_dit_num_layers = action_dit_num_layers
        self.action_dit_num_heads = action_dit_num_heads
        self.action_dit_head_dim = action_dit_head_dim
        self.action_dit_num_ts_buckets = action_dit_num_ts_buckets
        self.action_dit_attend_text_every = action_dit_attend_text_every
        self.action_dit_image_only_cross_attn = action_dit_image_only_cross_attn
        self.use_state = use_state
        self.state_dim = state_dim
        self.state_dropout_prob = state_dropout_prob
        self.action_dit_use_vlln = action_dit_use_vlln
        self.action_dit_add_pos_embed = action_dit_add_pos_embed
        self.use_6d_rotation          = use_6d_rotation
        self.use_relative_action      = use_relative_action
        self.use_indicator_prompt     = use_indicator_prompt
        self.action_downsample_factor = action_downsample_factor or {}
        self.dataset_fps = dict(dataset_fps) if dataset_fps is not None else {}
        self.action_expert_type = action_expert_type
        self.encode_action_horizon = encode_action_horizon
        self.sequence_order = sequence_order   # "aligned" or "lagged"; persisted to config.json
        self.action_expert_layers = action_expert_layers  # None = last layer only (old behavior)

        # Image reconstruction DiT (pixel-space, no VQ)
        self.enable_img_reconstruction = enable_img_reconstruction
        self.img_recon_loss_weight     = img_recon_loss_weight
        self.img_recon_patch_size      = img_recon_patch_size
        self.img_recon_dit_num_layers  = img_recon_dit_num_layers
        self.img_recon_dit_num_heads   = img_recon_dit_num_heads
        self.img_recon_dit_head_dim    = img_recon_dit_head_dim
        self.img_recon_save_freq       = img_recon_save_freq

        # 新增：vision tokenizer 配置
        self.enable_vision_tokenizer = enable_vision_tokenizer
        self.vision_tokenizer_path = vision_tokenizer_path
        self.vision_placeholder_token_id = vision_placeholder_token_id
        self.visual_token_pattern = visual_token_pattern
        self.boi_text_token_id = 151839   # <|extra_193|>  Begin Of Instruction text
        self.boi_obs_token_id  = 151840   # <|extra_194|>  Begin Of agent Obs
        self.eoa_obs_token_id  = 151841   # <|extra_195|>  End Of first-frame agent Obs
        self.eoi_text_token_id = 151838   # <|extra_192|>  End Of Instruction text
        self.next_special      = next_special        # str: None | "special" | "current"; replace next_obs input_ids in lagged mode
        self.next_obs_token_id = 151848              # <|extra_202|>; next_obs placeholder

        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )

    def _rope_scaling_validation(self):
        """
        Validate the `rope_scaling` configuration.
        """
        if self.rope_scaling is None:
            return

        if not isinstance(self.rope_scaling, dict) or len(self.rope_scaling) != 2:
            raise ValueError(
                "`rope_scaling` must be a dictionary with with two fields, `type` and `factor`, "
                f"got {self.rope_scaling}"
            )
        rope_scaling_type = self.rope_scaling.get("type", None)
        rope_scaling_factor = self.rope_scaling.get("factor", None)
        if rope_scaling_type is None or rope_scaling_type not in ["linear", "dynamic"]:
            raise ValueError(
                f"`rope_scaling`'s type field must be one of ['linear', 'dynamic'], got {rope_scaling_type}"
            )
        if rope_scaling_factor is None or not isinstance(rope_scaling_factor, float) or rope_scaling_factor <= 1.0:
            raise ValueError(f"`rope_scaling`'s factor field must be a float > 1, got {rope_scaling_factor}")
