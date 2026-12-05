import importlib.util
import os
from typing import Optional, Callable
from typing_extensions import Unpack, Tuple

import torch
from torch import nn
import torch.nn.functional as F

from torch.nn.attention.flex_attention import flex_attention, create_block_mask
from torch.nn.attention.flex_attention import BlockMask

from transformers import AutoTokenizer, TextStreamer
from transformers.generation import GenerationMixin
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from transformers.cache_utils import Cache, DynamicCache
from transformers.masking_utils import create_causal_mask

try:
    from src.tree_verify import tree_speculative_walk, tree_verification_mask
except ImportError:  # loaded as a standalone file (e.g. remote code next to tree_verify.py)
    try:
        from .tree_verify import tree_speculative_walk, tree_verification_mask
    except ImportError:
        tree_speculative_walk = tree_verification_mask = None
try:
    from src import dblast
except ImportError:
    try:
        from . import dblast
    except ImportError:
        dblast = None
try:
    from src import noise_coupling
except ImportError:
    try:
        from . import noise_coupling
    except ImportError:
        noise_coupling = None
try:
    from src import late_noise
except ImportError:
    try:
        from . import late_noise
    except ImportError:
        late_noise = None

from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3RotaryEmbedding as OrthrusRotaryEmbedding,
    Qwen3Config as OrthrusConfig,
    Qwen3PreTrainedModel as OrthrusPreTrainedModel,
    GradientCheckpointingLayer,
    FlashAttentionKwargs,
    Qwen3RMSNorm, 
    Qwen3MLP,
    Qwen3Attention,
    apply_rotary_pos_emb,
    eager_attention_forward,
    ALL_ATTENTION_FUNCTIONS,
)

_compiled_flex_attention = torch.compile(flex_attention, dynamic=False)
# Anchors are resampled every step, so the BlockMask is rebuilt every step. Uncompiled,
# create_block_mask materialises a dense (B, H, Q, KV) bool tensor first; compiled it is
# fused. Same trick as src/models/modeling_orthrus_qwen3_5.py.
_compiled_create_block_mask = torch.compile(create_block_mask, dynamic=False)


def _flex_flash_backend_available() -> bool:
    """FlashAttention-4 (CuTe DSL) backend for FlexAttention: Hopper/Blackwell, forward
    and backward with block sparsity. Needs `pip install flash-attn-4`. Set
    ORTHRUS_FLEX_BACKEND=TRITON to force the Triton kernels (e.g. on A100)."""
    forced = os.environ.get("ORTHRUS_FLEX_BACKEND")
    if forced:
        return forced.strip().upper() == "FLASH"
    try:
        return importlib.util.find_spec("flash_attn.cute") is not None
    except ModuleNotFoundError:
        # find_spec("package.submodule") raises when the parent package is absent.
        return False


_FLEX_BACKEND = "FLASH" if _flex_flash_backend_available() else "TRITON"


def fused_flex_attention(q, k, v, mask=None):
    return _compiled_flex_attention(
        q,
        k,
        v,
        block_mask=mask,
        enable_gqa=True,
        kernel_options={"BACKEND": _FLEX_BACKEND},
    )
    
def generate_dual_pass_mask(
    B: int,
    H: int | None,
    diffusion_length: int,
    ar_len: int,
    block_size: int,
    causal_limit: torch.Tensor,
    sparse_block_size: int = 128,
    compiled: bool = True,
    causal_within_block: bool = False,
):
    # `H` is accepted for signature compatibility but deliberately ignored: the mask does
    # not depend on the head, so it is built once and broadcast (H=None). Building it per
    # head costs num_heads x more memory/time and disables FA4's GQA packing.
    assert causal_limit is not None, "causal_limit tensor is required for dual-pass diffusion masking"
    if causal_limit.shape[1] != diffusion_length:
        raise ValueError(f"causal_limit shape mismatch: expected second dim={diffusion_length}, got {causal_limit.shape[1]}")

    def dual_pass_mask_fn(b, h, q_idx, kv_idx):
        is_kv_ar = kv_idx < ar_len
        valid_ar = is_kv_ar & (kv_idx <= causal_limit[b, q_idx])

        draft_kv_idx = kv_idx - ar_len
        q_block_id = q_idx // block_size
        kv_block_id = draft_kv_idx // block_size
        valid_diffusion = (~is_kv_ar) & (q_block_id == kv_block_id)
        if causal_within_block:
            valid_diffusion = valid_diffusion & (
                draft_kv_idx % block_size <= q_idx % block_size
            )
        return valid_ar | valid_diffusion

    builder = _compiled_create_block_mask if compiled else create_block_mask
    return builder(
        dual_pass_mask_fn,
        B=B,
        H=None,
        Q_LEN=diffusion_length,
        KV_LEN=ar_len + diffusion_length,
        device=causal_limit.device,
        BLOCK_SIZE=sparse_block_size,
    )


class OrthrusAttention(Qwen3Attention):
    def __init__(self, config: OrthrusConfig, layer_idx: int):
        super().__init__(config=config, layer_idx=layer_idx)
        self.layer_type = config.layer_types[layer_idx] if hasattr(config, "layer_types") else None
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = True

        self.q_proj = nn.Linear(config.hidden_size, config.num_attention_heads * self.head_dim, bias=config.attention_bias)
        self.q_proj_diff = nn.Linear(config.hidden_size, config.num_attention_heads * self.head_dim, bias=config.attention_bias)
        self.k_proj = nn.Linear(config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias)
        self.v_proj = nn.Linear(config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias)
        self.k_proj_diff = nn.Linear(config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias)
        self.v_proj_diff = nn.Linear(config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias)
        self.o_proj = nn.Linear(config.num_attention_heads * self.head_dim, config.hidden_size, bias=config.attention_bias)
        self.o_proj_diff = nn.Linear(config.num_attention_heads * self.head_dim, config.hidden_size, bias=config.attention_bias)
        
        self.q_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.q_norm_diff = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm_diff = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.sliding_window = config.sliding_window if self.layer_type == "sliding_attention" else None
        
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        past_key_values: Cache | None = None,
        use_cache: bool | None = False,
        is_diffusion_pass: bool = False,
        is_verification_pass: bool = False,
        causal_limit: torch.Tensor | None = None,
        ar_seq_len: int | None = None,
        flex_block_mask: BlockMask | None = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        
        if not (is_diffusion_pass or is_verification_pass):
            self.is_causal = True
            return super().forward(
                hidden_states=hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                **kwargs,
            )
        
        self.is_causal = False
        if past_key_values is None or ar_seq_len is None:
            raise ValueError(f"Both past_key_values and ar_seq_len are required for diffusion pass, but got past_key_values={past_key_values} and ar_seq_len={ar_seq_len}")
        
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        cos, sin = position_embeddings
        
        if is_diffusion_pass:
            query_states = self.q_norm_diff(self.q_proj_diff(hidden_states).view(hidden_shape)).transpose(1, 2)
            key_states = self.k_norm_diff(self.k_proj_diff(hidden_states).view(hidden_shape)).transpose(1, 2)
            value_states = self.v_proj_diff(hidden_states).view(hidden_shape).transpose(1, 2)
        else:
            # Frozen AR verification of a sampled draft: same causal target law as
            # generation, but packed blocks use a sparse block-causal mask.
            query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
            key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
            value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
        if is_verification_pass and getattr(self, "_stash_verification_kv", False):
            # Tree decoding copies the accepted chain's K/V into the cache from here,
            # instead of re-running the AR pass over the accepted tokens.
            self._stashed_kv = (key_states, value_states)
        
        shared_cache = past_key_values.layers[self.layer_idx]
        shared_key_states = shared_cache.keys
        shared_value_states = shared_cache.values
        
        assert shared_key_states.shape[2] == ar_seq_len and shared_value_states.shape[2] == ar_seq_len, f"Shared cache shorter than ar_seq_len at layer {self.layer_idx}: k_len={shared_key_states.shape[2]}, v_len={shared_value_states.shape[2]}, ar_seq_len={ar_seq_len}"
        shared_key_states = shared_key_states[:, :, :ar_seq_len, :]
        shared_value_states = shared_value_states[:, :, :ar_seq_len, :]
        
        key_states = torch.cat([shared_key_states, key_states], dim=2)
        value_states = torch.cat([shared_value_states, value_states], dim=2)
        
        if self.training:
            if flex_block_mask is None:
                raise ValueError(f"flex_block_mask is required for diffusion pass during training, but got flex_block_mask={flex_block_mask}")
            attn_output = fused_flex_attention(query_states, key_states, value_states, mask=flex_block_mask)
            attn_output = attn_output.transpose(1, 2)
        else:
            attention_interface: Callable = ALL_ATTENTION_FUNCTIONS.get_interface(
                self.config._attn_implementation, eager_attention_forward
            )
            
            attn_output, attn_weights = attention_interface(
                self,
                query_states,
                key_states,
                value_states,
                attention_mask,
                dropout=0.0 if not self.training else self.attention_dropout,
                scaling=self.scaling,
                sliding_window=self.sliding_window,
                is_causal=self.is_causal,
                **kwargs,
            )
            
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        output_projection = self.o_proj_diff if is_diffusion_pass else self.o_proj
        attn_output = output_projection(attn_output)
        
        return attn_output, None
    

class OrthrusDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: OrthrusConfig, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = OrthrusAttention(config=config, layer_idx=layer_idx)
        self.mlp = Qwen3MLP(config)
        self.input_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.attention_type = config.layer_types[layer_idx]
        
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        use_cache: bool | None = False,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        flex_block_mask: BlockMask | None = None,
        **kwargs,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            position_embeddings=position_embeddings,
            flex_block_mask=flex_block_mask,
            **kwargs,
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states
    

class OrthrusModel(OrthrusPreTrainedModel):
    _no_split_modules = ["OrthrusDecoderLayer"]
    
    def __init__(self, config: OrthrusConfig):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            [OrthrusDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = OrthrusRotaryEmbedding(config=config)
        self.gradient_checkpointing = False
        self.has_sliding_layers = "sliding_attention" in self.config.layer_types
        
        self.block_size = config.block_size
        self.mask_token_id = config.mask_token_id
        self.post_init()
    
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        use_cache: bool | None = None,
        cache_position: torch.LongTensor | None = None,
        is_diffusion_pass: bool = False,
        is_verification_pass: bool = False,
        causal_limit: torch.Tensor | None = None,
        ar_seq_len: int | None = None,
        causal_within_block: bool = False,
        **kwargs,
    ) -> BaseModelOutputWithPast:
        
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if use_cache and past_key_values is None:
            past_key_values = DynamicCache(config=self.config)

        if cache_position is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            sequence_length = inputs_embeds.shape[1]
            cache_position = torch.arange(
                past_seen_tokens, past_seen_tokens + sequence_length, device=inputs_embeds.device
            )

        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)
        
        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        
        flex_block_mask = None
        if self.training and (is_diffusion_pass or is_verification_pass):
            assert causal_limit is not None and ar_seq_len is not None, f"causal_limit={causal_limit} and ar_seq_len={ar_seq_len} are required for diffusion/verification pass during training"
            batch_size, diffusion_length = inputs_embeds.shape[:2]
            flex_block_mask = generate_dual_pass_mask(
                B=batch_size,
                H=None,
                diffusion_length=diffusion_length,
                ar_len=ar_seq_len,
                block_size=self.config.block_size,
                causal_limit=causal_limit,
                # Noise-conditioned drafting needs a causal diffusion pass: a draft
                # position may only see the revealed noise of positions <= its own,
                # otherwise verification is no longer lossless (src/noise_coupling.py).
                causal_within_block=is_verification_pass or causal_within_block,
            )
        
        if is_diffusion_pass or is_verification_pass or self.config._attn_implementation not in ["eager", "sdpa"]:
            causal_mask = attention_mask
        else:
            causal_mask = create_causal_mask(
                config=self.config,
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                position_ids=position_ids,
            )
        
        for decoder_layer in self.layers[: self.config.num_hidden_layers]:
            hidden_states = decoder_layer(
                hidden_states,
                attention_mask=causal_mask,
                position_embeddings=position_embeddings,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                cache_position=cache_position,
                is_diffusion_pass=is_diffusion_pass,
                is_verification_pass=is_verification_pass,
                causal_limit=causal_limit,
                ar_seq_len=ar_seq_len,
                flex_block_mask=flex_block_mask,
                **kwargs,
            )

        hidden_states = self.norm(hidden_states)
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values if use_cache else None,
        )


class OrthrusLM(OrthrusPreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}
    _tp_plan = {"lm_head": "colwise_gather_output"}
    _pp_plan = {"lm_head": (["hidden_states"], ["logits"])}
    
    def __init__(self, config):
        super().__init__(config)
        self.model = OrthrusModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        # Noise-conditioned drafting (src/noise_coupling.py): maps the revealed-noise
        # features of a block position into its diffusion input embedding. Zero-init,
        # so enabling it on an existing checkpoint changes nothing until trained.
        if getattr(config, "noise_reveal_top_m", None):
            self.noise_proj_diff = nn.Linear(2 * config.hidden_size, config.hidden_size,
                                             bias=False)
        # Late Noise Reveal: base diffusion logits are corrected after the final
        # attention layer, so no second diffusion pass and no causal noise mask.
        if getattr(config, "late_noise_reveal_top_m", None):
            rank = config.late_noise_reveal_rank
            self.late_noise_in_diff = nn.Linear(2 * config.hidden_size, rank, bias=False)
            self.late_noise_out_diff = nn.Linear(rank, config.hidden_size, bias=False)
        # DBLAST heads (src/dblast.py): K category expanders (one fused linear, with
        # bias) and the category prior head on the block-anchor state.
        num_categories = getattr(config, "dblast_num_categories", None) or 1
        if num_categories > 1:
            self.dblast_expander_diff = nn.Linear(
                config.hidden_size, num_categories * config.hidden_size, bias=True)
            self.dblast_prior_diff = nn.Linear(config.hidden_size, num_categories, bias=True)
        self.post_init()

    def _init_weights(self, module):
        super()._init_weights(module)
        if module is getattr(self, "noise_proj_diff", None):
            nn.init.zeros_(module.weight)
        if module is getattr(self, "late_noise_out_diff", None):
            nn.init.zeros_(module.weight)
        if module is getattr(self, "dblast_expander_diff", None):
            scale = getattr(self.config, "dblast_init_scale", 0.01) / self.config.hidden_size ** 0.5
            nn.init.normal_(module.weight, std=scale)
            nn.init.zeros_(module.bias)
        if module is getattr(self, "dblast_prior_diff", None):
            nn.init.zeros_(module.weight)
            nn.init.zeros_(module.bias)

    def reset_dblast_heads(self):
        """Expander: small random (branches near the base drafter, not identical);
        prior: zero (uniform). The paper leaves the initialization unspecified."""
        hidden = self.config.hidden_size
        scale = getattr(self.config, "dblast_init_scale", 0.01) / hidden ** 0.5
        with torch.no_grad():
            nn.init.normal_(self.dblast_expander_diff.weight, std=scale)
            nn.init.zeros_(self.dblast_expander_diff.bias)
            nn.init.zeros_(self.dblast_prior_diff.weight)
            nn.init.zeros_(self.dblast_prior_diff.bias)

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        cache_position: torch.LongTensor | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        is_diffusion_pass: bool = False,
        is_verification_pass: bool = False,
        causal_limit: torch.Tensor | None = None,
        ar_seq_len: int | None = None,
        noise_features: torch.Tensor | None = None,
        **kwargs,
    ) -> CausalLMOutputWithPast:
        
        if noise_features is not None:
            # Diffusion pass with revealed verifier noise: [batch, len, 2*hidden],
            # zeros where nothing is revealed (the anchor-free last offset).
            if not is_diffusion_pass:
                raise ValueError("noise_features is only defined for the diffusion pass.")
            embeds = self.model.embed_tokens(input_ids)
            inputs_embeds = embeds + self.noise_proj_diff(noise_features.to(embeds.dtype))
            input_ids = None
        outputs: BaseModelOutputWithPast = self.model(
            input_ids=input_ids,
            # Only the packed verification pass needs an explicit (tree) mask. The AR
            # path keeps ignoring it, exactly as before this change.
            attention_mask=attention_mask if (is_diffusion_pass or is_verification_pass)
            else None,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            cache_position=cache_position,
            is_diffusion_pass=is_diffusion_pass,
            is_verification_pass=is_verification_pass,
            causal_limit=causal_limit,
            ar_seq_len=ar_seq_len,
            **kwargs,
        )
        
        hidden_states = outputs.last_hidden_state
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        sliced_hidden_states = hidden_states[:, slice_indices, :]
        logits = self.lm_head(sliced_hidden_states)
        refine_k = getattr(self.config, "logits_fp32_topk", 0) or 0
        if refine_k > 0 and not self.training and not torch.is_grad_enabled():
            # Eval only: bf16 logits sit on a grid (step 0.25 for |logit| in [32, 64)), so
            # two kernel paths (block verification vs one-token AR) round near-ties
            # differently. Recompute the top-k candidates in fp32 from the same hidden
            # state; the rest of the vocabulary keeps its (upcast) bf16 value.
            top_ids = logits.topk(min(refine_k, logits.shape[-1]), dim=-1).indices   # [B, L, k]
            rows = self.lm_head.weight[top_ids].float()                              # [B, L, k, H]
            # Elementwise product + sum (not a matmul): never silently runs in TF32.
            refined = (sliced_hidden_states.float().unsqueeze(-2) * rows).sum(-1)       # [B, L, k]
            logits = logits.float().scatter(-1, top_ids, refined)
        
        return CausalLMOutputWithPast(
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=(hidden_states,),
            attentions=outputs.attentions,
        )
        
    def _tree_verify_round(self, anchor_token, draft_probs, block_position_ids,
                           past_key_values, start_idx, num_drafts, sample):
        """Sample N drafts, verify them in ONE packed AR pass, commit the accepted chain.

        anchor_token: [1, 1]; draft_probs: [D, V] (already top-k/top-p processed);
        block_position_ids: [1, D+1]. The cache holds positions < start_idx on entry and
        < start_idx + accepted + 1 on exit (the accepted chain's own K/V are copied from
        the verification pass, so no extra forward is needed).
        Returns (acceptance_len, next_token [1], proposed_block [1, D+1]).
        """
        if tree_speculative_walk is None:
            raise ImportError("num_drafts > 1 needs src/tree_verify.py next to the model.")
        if self.config._attn_implementation not in ("sdpa", "eager"):
            raise ValueError("tree verification needs an explicit 4-D mask: load the model "
                             "with attn_implementation='sdpa' (or 'eager').")
        block_len = draft_probs.shape[0] + 1
        chains = torch.multinomial(draft_probs.float(), num_drafts, replacement=True).T
        blocks = torch.cat([anchor_token.expand(num_drafts, 1), chains], dim=1)
        mask = tree_verification_mask(
            num_drafts, block_len, start_idx, dtype=self.model.embed_tokens.weight.dtype,
            device=blocks.device,
        )
        attention_modules = [
            layer.self_attn for layer in self.model.layers[: self.config.num_hidden_layers]
        ]
        for module in attention_modules:
            module._stash_verification_kv = True
        try:
            outputs = self(
                input_ids=blocks.reshape(1, num_drafts * block_len),
                position_ids=block_position_ids.repeat(1, num_drafts),
                past_key_values=past_key_values,
                attention_mask=mask,
                use_cache=False,
                is_verification_pass=True,
                ar_seq_len=start_idx,
            )
            logits = outputs.logits.reshape(num_drafts, block_len, -1)
            _, target_probs = sample(logits)
            chain, acceptance_len, next_token = tree_speculative_walk(
                chains, draft_probs, target_probs
            )
            lo = chain * block_len
            hi = lo + acceptance_len + 1
            for module in attention_modules:
                keys, values = module._stashed_kv
                past_key_values.update(
                    keys[:, :, lo:hi].contiguous(), values[:, :, lo:hi].contiguous(),
                    module.layer_idx,
                )
        finally:
            for module in attention_modules:
                module._stash_verification_kv = False
                module._stashed_kv = None
        return acceptance_len, next_token.reshape(1), blocks[chain:chain + 1]

    @torch.inference_mode()
    def generate(
        self,
        input_ids: torch.LongTensor,
        max_new_tokens: int = None,
        max_length: int = None,
        temperature: float = 0.0,
        top_k: int = 20,
        top_p: float = 0.8,
        eos_token_id: Optional[int] = None,
        streamer: Optional[TextStreamer] = None,
        use_diffusion_mode: bool = True,
        num_drafts: int = 1,
        **kwargs,
    ) -> torch.LongTensor:
        eos_token_id = eos_token_id or getattr(self.config, "eos_token_id", None)
        if not use_diffusion_mode:
            return super().generate(
                input_ids=input_ids,
                max_new_tokens=max_new_tokens,
                max_length=max_length,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                eos_token_id=eos_token_id,
                streamer=streamer,
                use_cache=True,
                **kwargs,
            )

        device = input_ids.device
        num_input_tokens = input_ids.shape[1]
        max_length = max_length or (num_input_tokens + max_new_tokens)
        block_size = self.config.block_size
        mask_token_id = self.config.mask_token_id
        past_key_values = DynamicCache(config=self.config)

        output_ids = torch.full((1, max_length + block_size), mask_token_id, dtype=torch.long, device=device)
        output_ids[:, :num_input_tokens] = input_ids

        if streamer:
            streamer.put(input_ids)

        def sample(logits: torch.Tensor):
            if temperature < 1e-5:
                return logits.argmax(dim=-1), None
            
            logits = logits / temperature
            if top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[..., [-1]]] = -float('Inf')
            if top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = 0
                logits[sorted_indices_to_remove.scatter(-1, sorted_indices, sorted_indices_to_remove)] = -float('Inf')
                
            probs = F.softmax(logits, dim=-1)
            return torch.multinomial(probs.view(-1, probs.size(-1)), 1).view(probs.shape[:-1]), probs

        # Initial Pass
        position_ids = torch.arange(num_input_tokens, device=device).unsqueeze(0)
        outputs = self(input_ids=input_ids, position_ids=position_ids, past_key_values=past_key_values)
        
        start_idx = num_input_tokens
        next_token, _ = sample(outputs.logits[:, -1, :])
        output_ids[:, start_idx] = next_token
        
        if streamer: streamer.put(next_token)
        if next_token.item() == eos_token_id:
            if streamer: streamer.end()
            return output_ids[:, :start_idx + 1]

        while start_idx < max_length - 1:
            diff_len = min(block_size, max_length - start_idx)
            diff_block_ids = torch.full((1, diff_len), mask_token_id, dtype=torch.long, device=device)
            diff_block_ids[:, 0] = output_ids[:, start_idx]
            diff_position_ids = torch.arange(start_idx, start_idx + diff_len, device=device).unsqueeze(0)

            # Diffusion Path (causal within the block for --causal-drafting checkpoints)
            causal_draft_mask = None
            if getattr(self.config, "causal_drafting", False):
                causal_draft_mask = tree_verification_mask(
                    1, diff_len, start_idx, dtype=self.model.embed_tokens.weight.dtype,
                    device=device,
                )
            diff_outputs = self(
                input_ids=diff_block_ids,
                position_ids=diff_position_ids,
                past_key_values=past_key_values,
                use_cache=False,
                is_diffusion_pass=True,
                ar_seq_len=start_idx,
                attention_mask=causal_draft_mask,
            )
            
            noise_reveal = None
            if (getattr(self.config, "noise_reveal_top_m", None) and temperature >= 1e-5
                    and diff_len > 1):
                if num_drafts > 1:
                    raise ValueError("noise-conditioned decoding verifies one draft; "
                                     "use num_drafts=1.")
                # Support from the noise-free proposal (independent of the noise), then
                # reveal the verifier's Gumbel noise there and draft again.
                support = (diff_outputs.logits[0, :-1].float() / temperature).topk(
                    self.config.noise_reveal_top_m, dim=-1).indices          # [D, m]
                gumbel = noise_coupling.sample_gumbel(support.shape, device=device)
                features = noise_coupling.noise_features(
                    self.model.embed_tokens.weight, support, gumbel)
                features = torch.cat([features, features.new_zeros(1, features.shape[-1])])
                if self.config._attn_implementation not in ("sdpa", "eager"):
                    raise ValueError("noise-conditioned decoding needs a causal in-block "
                                     "mask: use attn_implementation='sdpa' or 'eager'.")
                # Causal within the block: position i sees only noise of positions <= i.
                causal_block_mask = tree_verification_mask(
                    1, diff_len, start_idx, dtype=self.model.embed_tokens.weight.dtype,
                    device=device,
                )
                diff_outputs = self(
                    input_ids=diff_block_ids,
                    position_ids=diff_position_ids,
                    past_key_values=past_key_values,
                    use_cache=False,
                    is_diffusion_pass=True,
                    ar_seq_len=start_idx,
                    attention_mask=causal_block_mask,
                    noise_features=features.unsqueeze(0),
                )
                noise_reveal = (support, gumbel)

            late_noise_reveal = None
            late_m = getattr(self.config, "late_noise_reveal_top_m", None)
            if late_m and temperature >= 1e-5 and diff_len > 1:
                if num_drafts > 1:
                    raise ValueError("late noise decoding verifies one draft; use num_drafts=1.")
                if noise_reveal is not None:
                    raise ValueError("noise-eal and late-noise-eal cannot be combined.")
                if late_noise is None or noise_coupling is None:
                    raise ImportError("late noise decoding needs late_noise.py and noise_coupling.py.")
                # Everything needed to choose support/gate comes from this SAME diffusion
                # pass and is fixed before Gumbel noise is drawn.
                base_logits = diff_outputs.logits[0, :-1]
                support, reveal_mask = late_noise.select_support_and_gate(
                    base_logits / temperature, late_m,
                    self.config.late_noise_entropy_threshold,
                )
                gumbel = noise_coupling.sample_gumbel(support.shape, device=device)
                features = noise_coupling.noise_features(
                    self.model.embed_tokens.weight, support, gumbel)
                features = features * reveal_mask.unsqueeze(-1).to(features.dtype)
                corrected_logits = late_noise.apply_late_noise_to_logits(
                    base_logits, features, reveal_mask,
                    self.late_noise_in_diff.weight, self.late_noise_out_diff.weight,
                    self.lm_head.weight,
                )
                # The last offset is not a draft position and keeps its base logits.
                diff_outputs.logits = torch.cat(
                    [corrected_logits.unsqueeze(0), diff_outputs.logits[:, -1:, :]], dim=1)
                late_noise_reveal = (support, gumbel, reveal_mask)

            dblast_state = None
            dblast_k = getattr(self.config, "dblast_num_categories", None)
            if dblast_k and temperature >= 1e-5 and diff_len > 1:
                if num_drafts > 1 or noise_reveal is not None or late_noise_reveal is not None:
                    raise ValueError("DBLAST decoding cannot be combined with tree or "
                                     "noise-conditioned decoding.")
                # Greedy-branch decoder: per-branch argmax drafts, z ~ softmax(prior/Z_T).
                hidden = diff_outputs.hidden_states[0][0, :-1]                    # [D, H]
                expander = getattr(self, "dblast_expander_diff", None)
                prior = getattr(self, "dblast_prior_diff", None)
                branches = dblast.branch_hidden(
                    hidden, getattr(expander, "weight", None), getattr(expander, "bias", None),
                    dblast_k)
                branch_tokens = self.lm_head(branches).argmax(dim=-1).T            # [K, D]
                if dblast_k == 1:
                    category_probs = torch.ones(1, device=device)
                else:
                    prior_logits = prior(hidden[0]).float()
                    z_temperature = getattr(self.config, "dblast_category_temperature", 1.0)
                    if z_temperature <= 0:
                        category_probs = F.one_hot(prior_logits.argmax(), dblast_k).float()
                    else:
                        category_probs = torch.softmax(prior_logits / z_temperature, dim=-1)
                chosen = int(torch.multinomial(category_probs, 1))
                diff_tokens = branch_tokens[chosen].unsqueeze(0)
                diff_probs = None
                dblast_state = (branch_tokens, category_probs, chosen)
            elif diff_len > 1:
                diff_tokens, diff_probs = sample(diff_outputs.logits[:, :-1, :])
            else:
                diff_tokens, diff_probs = torch.empty((1, 0), dtype=torch.long, device=device), None

            proposed_block = torch.cat([output_ids[:, start_idx:start_idx+1], diff_tokens], dim=1)

            if num_drafts > 1 and temperature >= 1e-5 and diff_len > 1:
                # Tree verification of several i.i.d. drafts (src/tree_verify.py).
                acceptance_len, next_token, proposed_block = self._tree_verify_round(
                    output_ids[:, start_idx:start_idx + 1], diff_probs[0],
                    diff_position_ids, past_key_values, start_idx, num_drafts, sample,
                )
            else:
                # Autoregressive Path for Intra-model Consistency
                ar_outputs = self(
                    input_ids=proposed_block,
                    position_ids=diff_position_ids,
                    past_key_values=past_key_values,
                    use_cache=True,
                    is_diffusion_pass=False,
                )
                ar_tokens, ar_probs = sample(ar_outputs.logits)

                acceptance_len = 0
                if dblast_state is not None:
                    branch_tokens, category_probs, chosen = dblast_state
                    acceptance_len, next_token = dblast.greedy_branch_step(
                        branch_tokens, category_probs, ar_probs[0], chosen)
                elif noise_reveal is not None:
                    # Verify against the revealed laws p(.|G_S) (lossless for p).
                    acceptance_len, next_token = (
                        noise_coupling.noise_conditioned_speculative_step(
                            diff_tokens[0], diff_probs[0], ar_probs[0], *noise_reveal)
                    )
                elif late_noise_reveal is not None:
                    # Gated rows use the plain target; revealed rows use p(.|G_S).
                    acceptance_len, next_token = (
                        noise_coupling.noise_conditioned_speculative_step(
                            diff_tokens[0], diff_probs[0], ar_probs[0],
                            *late_noise_reveal)
                    )
                elif temperature < 1e-5:
                    accept_tol = getattr(self.config, "greedy_accept_tol", 0.0) or 0.0
                    if accept_tol > 0:
                        # Accept a draft token whose verifier logit is within accept_tol of
                        # the verifier's max: bf16 cannot tell such near-ties apart.
                        verify_logits = ar_outputs.logits[0, :-1].float()          # [D, V]
                        draft_logit = verify_logits.gather(
                            -1, diff_tokens[0].unsqueeze(-1)).squeeze(-1)        # [D]
                        matches = (draft_logit >= verify_logits.max(dim=-1).values
                                   - accept_tol).unsqueeze(0)
                    else:
                        matches = (diff_tokens == ar_tokens[:, :-1])
                    acceptance_len = matches.cumprod(dim=1).sum(dim=1)[0].item()
                    next_token = ar_tokens[:, acceptance_len]
                    tolerant_log = getattr(self, "_tolerant_accepts", None)
                    if tolerant_log is not None and acceptance_len > 0:
                        # Accepted draft tokens that differ from the verifier's argmax.
                        tolerant_log.append(int((diff_tokens[0, :acceptance_len]
                                                 != ar_tokens[0, :acceptance_len]).sum()))
                    details = getattr(self, "_tolerant_details", None)              # <<< НОВОЕ
                    if details is not None and acceptance_len > 0:                  # <<< НОВОЕ
                        verify_logits = ar_outputs.logits[0, :acceptance_len].float()   # [A, V]
                        differs = (diff_tokens[0, :acceptance_len]
                                   != ar_tokens[0, :acceptance_len]).nonzero().flatten().tolist()
                        for i in differs:
                            vals, ids = verify_logits[i].topk(5)
                            draft_tok = int(diff_tokens[0, i])
                            details.append((
                                start_idx + 1 + i,                  # абсолютная позиция токена
                                draft_tok,
                                int(ar_tokens[0, i]),               # argmax верификатора
                                float(verify_logits[i, draft_tok]),  # логит токена драфтера
                                vals.tolist(), ids.tolist(),
                            ))   

                    cycle_log = getattr(self, "_draft_cycles", None)
                    if cycle_log is not None:
                        num_draft = diff_tokens.shape[1]
                        record = {
                            "pos": start_idx + 1,                       # позиция 1-го токена драфта
                            "draft": diff_tokens[0].tolist(),           # что предложил драфтер
                            "verify": ar_tokens[0, :num_draft].tolist(),  # argmax верификатора там же
                            "accepted": int(acceptance_len),
                        }
                        if acceptance_len < num_draft:                  # была ошибка
                            j = int(acceptance_len)
                            row = ar_outputs.logits[0, j].float()
                            draft_tok = int(diff_tokens[0, j])
                            vals, ids = row.topk(5)
                            record["reject"] = {
                                "draft_logit": float(row[draft_tok]),
                                "draft_rank": int((row > row[draft_tok]).sum()) + 1,  # место у верификатора
                                "top_vals": vals.tolist(),
                                "top_ids": ids.tolist(),
                            }
                        cycle_log.append(record)                                                  
                else:
                    for i in range(diff_tokens.shape[1]):
                        q_prob = diff_probs[0, i, diff_tokens[0, i]]
                        p_prob = ar_probs[0, i, diff_tokens[0, i]]
                        if torch.rand(1, device=device).item() < min(1.0, (p_prob / max(q_prob, 1e-8)).item()):
                            acceptance_len += 1
                        else:
                            break
                
                    p_dist = ar_probs[0, acceptance_len]
                    if acceptance_len < diff_tokens.shape[1]:
                        residual = torch.clamp(p_dist - diff_probs[0, acceptance_len], min=0.0)
                        residual_sum = residual.sum()
                        next_token = torch.multinomial(residual / residual_sum if residual_sum > 1e-5 else p_dist, 1)
                    else:
                        next_token = torch.multinomial(p_dist, 1)
                
                    cycle_log = getattr(self, "_draft_cycles", None)                   # <<< НОВОЕ
                    if cycle_log is not None and diff_tokens.shape[1] > 0:
                        num_draft = diff_tokens.shape[1]
                        idx = torch.arange(num_draft, device=device)
                        draft = diff_tokens[0]
                        record = {
                            "pos": start_idx + 1,
                            "draft": draft.tolist(),
                            "accepted": int(acceptance_len),
                            "p": ar_probs[0, idx, draft].tolist(),     # вероятность у верификатора
                            "q": diff_probs[0, idx, draft].tolist(),   # вероятность у драфтера
                            "next": int(next_token.reshape(-1)[0]),    # что выбрано взамен
                        }
                        if acceptance_len < num_draft:
                            j = int(acceptance_len)
                            pv, pi = ar_probs[0, j].topk(5)
                            qv, qi = diff_probs[0, j].topk(5)
                            record["reject"] = {"p_top": pv.tolist(), "p_ids": pi.tolist(),
                                                "q_top": qv.tolist(), "q_ids": qi.tolist()}
                        cycle_log.append(record)                                       # <<< конец нового                        

            acceptance_log = getattr(self, "_acceptance_log", None)
            if acceptance_log is not None and diff_len > 1:
                acceptance_log.append((int(acceptance_len), diff_len - 1))
            end_idx = start_idx + acceptance_len + 1
            accepted_block = proposed_block[:, :acceptance_len + 1]
            
            eos_positions = (accepted_block == eos_token_id).nonzero()
            if len(eos_positions) > 0:
                eos_offset = eos_positions[0, -1].item()
                output_ids[:, start_idx : start_idx + eos_offset + 1] = accepted_block[:, :eos_offset + 1]
                if streamer:
                    streamer.put(accepted_block[:, 1 : eos_offset + 1])
                    streamer.end()
                return output_ids[:, : start_idx + eos_offset + 1]

            output_ids[:, start_idx:end_idx] = accepted_block
            if streamer and acceptance_len > 0:
                streamer.put(accepted_block[:, 1:])
            
            start_idx = end_idx
            past_key_values.crop(start_idx)

            if start_idx < max_length:
                output_ids[:, start_idx] = next_token
                if streamer: streamer.put(next_token)
                
                if next_token.item() == eos_token_id:
                    if streamer: streamer.end()
                    return output_ids[:, :start_idx + 1]

        if streamer: streamer.end()
        return output_ids[:, :max_length]