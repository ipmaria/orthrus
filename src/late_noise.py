"""Late Noise Reveal (LNR): condition draft logits without a second transformer pass.

The ordinary bidirectional diffusion pass produces base logits first. Support and the
optional entropy gate are computed from those logits BEFORE any Gumbel noise is drawn.
A low-rank adapter then adds a noise-dependent correction directly to the logits. No
attention layer consumes the noise, so a position cannot leak revealed noise to another
position; the usual causal in-block mask is not needed.

Only the adapter is meant to be trained. With a zero-initialized output projection, or
with every gate entry disabled, the proposal is exactly the original noise-free draft.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def select_support_and_gate(
    base_logits: torch.Tensor,
    top_m: int,
    entropy_threshold: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return top-m support and a high-entropy gate, both independent of Gumbel noise.

    base_logits: [..., V]. Support: [..., m]. Gate: [...] bool. A non-positive
    threshold enables every position; otherwise only positions whose base predictive
    entropy is strictly greater than the threshold are revealed.
    """
    if top_m < 1 or top_m > base_logits.shape[-1]:
        raise ValueError(f"top_m must be in [1, vocab], got {top_m}.")
    support = base_logits.float().topk(top_m, dim=-1).indices
    if entropy_threshold <= 0.0:
        return support, torch.ones(base_logits.shape[:-1], dtype=torch.bool,
                                   device=base_logits.device)
    probabilities = F.softmax(base_logits.float(), dim=-1)
    entropy = -(probabilities * probabilities.clamp_min(1e-30).log()).sum(dim=-1)
    return support, entropy > entropy_threshold


def late_noise_delta(
    features: torch.Tensor,
    in_weight: torch.Tensor,
    out_weight: torch.Tensor,
) -> torch.Tensor:
    """Low-rank SiLU adapter: [..., 2H] -> [..., H]."""
    hidden = F.linear(features.to(in_weight.dtype), in_weight)
    return F.linear(F.silu(hidden), out_weight)


def apply_late_noise_to_logits(
    base_logits: torch.Tensor,
    features: torch.Tensor,
    reveal_mask: torch.Tensor,
    in_weight: torch.Tensor,
    out_weight: torch.Tensor,
    lm_head_weight: torch.Tensor,
) -> torch.Tensor:
    """Add W @ adapter(features) to base logits only where reveal_mask is true.

    Disabled rows are selected verbatim from base_logits. In particular, m=0 fallback
    does not depend on the noise features or on either adapter weight.
    """
    if base_logits.shape[:-1] != reveal_mask.shape:
        raise ValueError("reveal_mask must match base_logits' leading dimensions.")
    if features.shape[:-1] != reveal_mask.shape:
        raise ValueError("features and reveal_mask leading dimensions must match.")
    delta = late_noise_delta(features, in_weight, out_weight)
    correction = F.linear(delta, lm_head_weight).to(base_logits.dtype)
    return torch.where(reveal_mask.unsqueeze(-1), base_logits + correction, base_logits)
