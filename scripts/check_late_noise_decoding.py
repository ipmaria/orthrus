"""GPU checks for late noise-revealed (LNR) decoding on a real checkpoint.

    python scripts/check_late_noise_decoding.py --model-dir ck/lnr/final
    python scripts/check_late_noise_decoding.py --model-dir $S1 --enable-top-m 32

With --enable-top-m on a tp-B checkpoint, a zero low-rank adapter is attached. This
exercises LNR verification while keeping the proposal exactly equal to the base draft.
The script checks losslessness against AR, then measures accepted tokens/cycle and tok/s.
Unlike noise-B, both plain Orthrus and LNR use two model passes per speculative cycle.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.check_noise_decoding import (  # noqa: E402
    PROMPT, continuations, entropy, log_likelihoods, permutation_p_value,
    position_counts, tv, z_score,
)
from src.eval.metrics import ForwardPassCounter  # noqa: E402
from src.eval.runner import build_input_ids, load_model  # noqa: E402


@torch.inference_mode()
def run(model, input_ids, args, top_m):
    model.config.noise_reveal_top_m = None
    model.config.causal_drafting = False
    model.config.late_noise_reveal_top_m = top_m
    model.config.late_noise_entropy_threshold = args.entropy_threshold
    for _ in range(2):
        model.generate(input_ids=input_ids, max_new_tokens=args.speed_tokens,
                       temperature=args.temperature, top_k=0, top_p=1.0)
    tokens = passes = seconds = 0.0
    counter = ForwardPassCounter(model)
    for _ in range(args.speed_runs):
        with counter:
            torch.cuda.synchronize()
            begin = time.perf_counter()
            out = model.generate(input_ids=input_ids, max_new_tokens=args.speed_tokens,
                                 temperature=args.temperature, top_k=0, top_p=1.0)
            torch.cuda.synchronize()
        seconds += time.perf_counter() - begin
        tokens += out.shape[1] - input_ids.shape[1]
        passes += counter.count
    cycles = (passes - args.speed_runs) / 2
    return tokens / seconds, tokens / max(cycles, 1) - 1.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", required=True)
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--enable-top-m", type=int, default=None)
    p.add_argument("--rank", type=int, default=64)
    p.add_argument("--entropy-threshold", type=float, default=0.0)
    p.add_argument("--check-offset", type=int, default=16)
    p.add_argument("--check-span", type=int, default=8)
    p.add_argument("--permutations", type=int, default=200)
    p.add_argument("--samples", type=int, default=2000)
    p.add_argument("--speed-tokens", type=int, default=512)
    p.add_argument("--speed-runs", type=int, default=5)
    args = p.parse_args()

    model, tokenizer = load_model(args.model_dir, dtype=args.dtype,
                                  attn_implementation="sdpa")
    m = args.enable_top_m or getattr(model.config, "late_noise_reveal_top_m", None)
    if not m:
        raise ValueError("checkpoint has no LNR adapter: pass --enable-top-m M.")
    if not hasattr(model, "late_noise_in_diff"):
        hidden = model.config.hidden_size
        model.late_noise_in_diff = nn.Linear(2 * hidden, args.rank, bias=False).to(
            device=model.device, dtype=model.dtype)
        model.late_noise_out_diff = nn.Linear(args.rank, hidden, bias=False).to(
            device=model.device, dtype=model.dtype)
        nn.init.zeros_(model.late_noise_out_diff.weight)
    input_ids = build_input_ids(tokenizer, PROMPT).to(model.device)

    n_tokens = args.check_offset + args.check_span
    print(f"== 1. losslessness: {args.samples} continuations of {n_tokens} tokens per sampler, "
          f"LNR (top-{m}, entropy>{args.entropy_threshold}) vs AR, T={args.temperature}")
    model.config.noise_reveal_top_m = None
    model.config.causal_drafting = False
    model.config.late_noise_reveal_top_m = m
    model.config.late_noise_entropy_threshold = args.entropy_threshold
    ar_a = continuations(model, input_ids, n_tokens, args.temperature, args.samples, False)
    ar_b = continuations(model, input_ids, n_tokens, args.temperature, args.samples, False)
    lnr = continuations(model, input_ids, n_tokens, args.temperature, args.samples, True)

    ca, cb, cn = (position_counts(x, args.check_offset, args.check_span)
                  for x in (ar_a, ar_b, lnr))
    tv_lnr = sum(tv(n_, a_, args.samples) for n_, a_ in zip(cn, ca)) / args.check_span
    tv_floor = sum(tv(b_, a_, args.samples) for b_, a_ in zip(cb, ca)) / args.check_span
    ent = sum(entropy(a_, args.samples) for a_ in ca) / args.check_span
    print(f"a. mean per-position TV over positions [{args.check_offset}, {n_tokens}): "
          f"LNR vs AR {tv_lnr:.4f} | AR vs AR floor {tv_floor:.4f} | "
          f"mean empirical entropy {ent:.2f} nats")
    if ent < 0.3:
        print("   WARNING: these positions are nearly deterministic; raise --check-offset.")
    _, p_lnr = permutation_p_value(lnr, ar_a, args.check_offset, args.check_span,
                                   args.permutations)
    _, p_ar = permutation_p_value(ar_b, ar_a, args.check_offset, args.check_span,
                                  args.permutations, seed=1)
    print(f"   permutation test ({args.permutations} splits): LNR vs AR p={p_lnr:.3f} | "
          f"AR vs AR p={p_ar:.3f}  (p > 0.01 passes)")

    la = log_likelihoods(model, input_ids, ar_a, args.temperature)
    lb = log_likelihoods(model, input_ids, ar_b, args.temperature)
    ln = log_likelihoods(model, input_ids, lnr, args.temperature)
    print(f"b. AR log-likelihood z-test: LNR vs AR z={z_score(ln, la):+.2f} | "
          f"AR vs AR z={z_score(lb, la):+.2f}  (|z| < 3 passes; mean logL "
          f"AR {sum(la) / len(la):.2f}, LNR {sum(ln) / len(ln):.2f})")

    print("== 2. acceptance and speed (two model passes/cycle in every row)")
    for label, setting in (("LNR off", None),
                           (f"LNR top-{m}", m),
                           ("LNR off (again)", None)):
        speed, accept = run(model, input_ids, args, setting)
        print(f"{label:>18}: accepted/cycle={accept:.2f}  {speed:.1f} tok/s")


if __name__ == "__main__":
    main()
