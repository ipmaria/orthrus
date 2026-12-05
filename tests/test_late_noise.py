"""Torch-only tests for Late Noise Reveal (LNR)."""

from __future__ import annotations

from itertools import product
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from src.late_noise import (
    apply_late_noise_to_logits,
    late_noise_delta,
    select_support_and_gate,
)
from src.noise_coupling import (
    noise_conditioned_speculative_step,
    revealed_law,
    sample_gumbel,
)
from src.train.dual_pass import late_noise_conditioned_dual_pass
from src.train.loss import IGNORE_INDEX
from src.train.loss_kl import (
    fused_linear_conditioned_target_path,
    fused_linear_late_noise_target_path,
)


def test_support_and_entropy_gate_are_noise_free():
    logits = torch.tensor([[20.0, 0.0, -1.0, -2.0], [0.0, 0.1, -0.1, 0.05]])
    support, enabled = select_support_and_gate(logits, top_m=2, entropy_threshold=1.0)
    assert support.shape == (2, 2)
    assert torch.equal(support[0], torch.tensor([0, 1]))
    assert enabled.tolist() == [False, True]
    _, all_enabled = select_support_and_gate(logits, top_m=2, entropy_threshold=0.0)
    assert all_enabled.all()


def test_zero_adapter_and_disabled_rows_preserve_base_logits_exactly():
    torch.manual_seed(1)
    base = torch.randn(3, 7)
    features = torch.randn(3, 8)
    in_weight = torch.randn(2, 8)
    out_weight = torch.zeros(4, 2)
    head = torch.randn(7, 4)
    enabled = torch.tensor([True, False, True])
    got = apply_late_noise_to_logits(base, features, enabled, in_weight, out_weight, head)
    assert torch.equal(got, base)

    out_weight.normal_()
    got = apply_late_noise_to_logits(base, features, enabled, in_weight, out_weight, head)
    assert torch.equal(got[1], base[1])
    assert not torch.equal(got[0], base[0])


def test_late_adapter_is_position_local():
    """Changing another row's noise cannot change this row's corrected logits."""
    torch.manual_seed(2)
    base = torch.randn(3, 9)
    features = torch.randn(3, 8)
    in_weight = torch.randn(5, 8)
    out_weight = torch.randn(4, 5) * 0.1
    head = torch.randn(9, 4)
    enabled = torch.ones(3, dtype=torch.bool)
    first = apply_late_noise_to_logits(base, features, enabled, in_weight, out_weight, head)
    changed = features.clone()
    changed[1:] += 1000.0
    second = apply_late_noise_to_logits(base, changed, enabled, in_weight, out_weight, head)
    assert torch.equal(first[0], second[0])


def test_gated_revealed_law_off_is_plain_target():
    torch.manual_seed(3)
    p = F.softmax(torch.randn(4, 6), dim=-1)
    support = torch.tensor([[0, 2, 4]] * 4)
    gumbel = sample_gumbel((4, 3))
    enabled = torch.tensor([False, True, False, True])
    got = revealed_law(p, support, gumbel, enabled)
    assert torch.equal(got[0], p[0])
    assert torch.equal(got[2], p[2])
    assert not torch.allclose(got[1], p[1])


def test_late_gated_round_is_lossless():
    """Position i uses only G_i; position zero also exercises the plain-law gate."""
    torch.manual_seed(13)
    vocab, depth, top_m, trials = 3, 2, 2, 50000
    p0 = F.softmax(torch.randn(vocab) * 1.5, dim=-1)
    transition = F.softmax(torch.randn(vocab, vocab) * 1.5, dim=-1)
    cond = lambda prefix: p0 if not prefix else transition[prefix[-1]]
    support = torch.tensor([[0, 2], [1, 2]])
    enabled = torch.tensor([False, True])
    theta = torch.randn(depth, vocab)
    coupling = torch.randn(depth, top_m) * 1.5

    counts = {}
    for _ in range(trials):
        gumbel = sample_gumbel((depth, top_m))
        logits = theta.clone()
        for s in range(depth):
            if enabled[s]:
                logits[s, support[s]] += coupling[s] * gumbel[s]
        q = F.softmax(logits, dim=-1)
        draft = torch.multinomial(q, 1).squeeze(-1)
        target = torch.stack([cond(draft[:s].tolist()) for s in range(depth + 1)])
        accepted, next_token = noise_conditioned_speculative_step(
            draft, q, target, support, gumbel, reveal_mask=enabled)
        seq = draft[:accepted].tolist() + [int(next_token)]
        while len(seq) < depth + 1:
            seq.append(int(torch.multinomial(cond(seq), 1)))
        key = tuple(seq[:depth + 1])
        counts[key] = counts.get(key, 0) + 1

    def exact(seq):
        probability = 1.0
        for t in range(len(seq)):
            probability *= float(cond(list(seq[:t]))[seq[t]])
        return probability

    tv = 0.5 * sum(abs(counts.get(seq, 0) / trials - exact(seq))
                   for seq in product(range(vocab), repeat=depth + 1))
    assert tv < 0.02, tv


def test_late_loss_all_off_matches_plain_conditioned_target_path():
    torch.manual_seed(4)
    blocks, block_size, hidden, vocab, rank = 3, 4, 5, 11, 2
    base_hidden = torch.randn(blocks * block_size, hidden)
    features = torch.randn(blocks * block_size, 2 * hidden)
    enabled = torch.zeros(blocks * block_size, dtype=torch.bool)
    log_target = torch.log(torch.rand(blocks * block_size) * 0.9 + 0.05)
    labels = torch.randint(0, vocab, (blocks, block_size))
    labels[:, -1] = IGNORE_INDEX
    labels = labels.reshape(-1)
    head = torch.randn(vocab, hidden)
    in_weight = torch.randn(rank, 2 * hidden, requires_grad=True)
    out_weight = torch.randn(hidden, rank, requires_grad=True)
    got = fused_linear_late_noise_target_path(
        head, base_hidden, features, enabled, log_target, labels,
        in_weight, out_weight, block_size, chunk_size=3)
    expected = fused_linear_conditioned_target_path(
        head, base_hidden, log_target, labels, block_size, chunk_size=3)
    assert torch.allclose(got, expected, atol=1e-6)


def test_late_loss_matches_dense_value_and_adapter_gradients():
    torch.manual_seed(5)
    blocks, block_size, hidden, vocab, rank = 2, 4, 3, 9, 2
    n = blocks * block_size
    base_hidden = torch.randn(n, hidden)
    features = torch.randn(n, 2 * hidden)
    enabled = torch.tensor([True, False, True, False] * blocks)
    log_target = torch.log(torch.rand(n) * 0.9 + 0.05)
    labels = torch.randint(0, vocab, (blocks, block_size))
    labels[:, -1] = IGNORE_INDEX
    labels = labels.reshape(-1)
    head = torch.randn(vocab, hidden) * 0.4
    in_weight = torch.randn(rank, 2 * hidden, requires_grad=True)
    out_weight = torch.randn(hidden, rank, requires_grad=True)
    got = fused_linear_late_noise_target_path(
        head, base_hidden, features, enabled, log_target, labels,
        in_weight, out_weight, block_size, chunk_size=3, temperature=0.7)

    ref_in = in_weight.detach().clone().requires_grad_(True)
    ref_out = out_weight.detach().clone().requires_grad_(True)
    delta = F.silu(F.linear(features, ref_in))
    delta = F.linear(delta, ref_out)
    correction = F.linear(delta, head)
    base_logits = F.linear(base_hidden, head)
    logits = torch.where(enabled.unsqueeze(-1), base_logits + correction, base_logits)
    log_q = F.log_softmax(logits / 0.7, dim=-1).gather(
        -1, labels.clamp_min(0).unsqueeze(-1)).squeeze(-1)
    total = 0.0
    kept = 0
    for block in range(blocks):
        survival, value = 1.0, 0.0
        for offset in range(block_size - 1):
            i = block * block_size + offset
            if labels[i] == IGNORE_INDEX:
                break
            survival = survival * torch.exp(torch.clamp(log_q[i] - log_target[i], max=0.0))
            value = value + survival
        if not isinstance(value, float):
            total = total + value
            kept += 1
    expected = -total / kept
    assert torch.allclose(got, expected, atol=1e-5), (got, expected)
    got.backward()
    expected.backward()
    assert torch.allclose(in_weight.grad, ref_in.grad, atol=2e-5)
    assert torch.allclose(out_weight.grad, ref_out.grad, atol=2e-5)


def test_late_dual_pass_calls_model_twice_and_shapes_match():
    torch.manual_seed(6)
    batch, anchors_n, block_size, seq_len, hidden, vocab = 2, 2, 4, 24, 4, 13
    input_ids = torch.randint(0, vocab, (batch, seq_len))
    anchors = torch.tensor([[1, 8], [2, 9]])

    class FakeModel:
        def __init__(self):
            self.calls = 0

        def __call__(self, input_ids, **kwargs):
            self.calls += 1
            output_hidden = F.one_hot(input_ids % hidden, num_classes=hidden).float()
            cache = object() if kwargs.get("use_cache", False) else None
            return SimpleNamespace(hidden_states=(output_hidden,), past_key_values=cache)

    model = FakeModel()
    head = torch.randn(vocab, hidden)
    embed = torch.randn(vocab, hidden)
    student, features, enabled, log_target, labels = late_noise_conditioned_dual_pass(
        model, input_ids, anchors, block_size, mask_token_id=12,
        lm_head_weight=head, embed_weight=embed, top_m=3, chunk_size=5)
    n = batch * anchors_n * block_size
    assert model.calls == 2
    assert student.shape == (n, hidden)
    assert features.shape == (n, 2 * hidden)
    assert enabled.shape == labels.shape == log_target.shape == (n,)
    assert not enabled.reshape(batch, anchors_n, block_size)[:, :, -1].any()
    valid = labels != IGNORE_INDEX
    assert torch.isfinite(log_target[valid]).all()
