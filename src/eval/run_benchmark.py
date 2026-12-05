"""Reproduce Table 1 (TPF + speedup) and the accuracy tables, with a losslessness check.

    python -m src.eval.run_benchmark --model-dir chiennv/Orthrus-Qwen3-8B \
      --tasks gsm8k math500 humaneval --temperature 0 --output-dir results/qwen3-8b

What it measures per task:
  * TPF for the dual-view decoder and for the sequential AR baseline (Eq. 9).
  * Average acceptance length -- accepted draft tokens per consensus cycle, the
    Figure 4 (left) metric. This is NOT the TPF column: MATH-500/Qwen3-8B is TPF
    6.35 against an acceptance length of 11.7. See `metrics.py` for the identity.
  * Measured wall-clock speedup (Table 1's speedup column is not the TPF ratio).
  * Accuracy for both decoders.
  * Whether the two token streams are IDENTICAL at temperature 0 -- the paper's
    central claim (3.3) is exact distribution matching, so any divergence here is a
    bug, not a rounding artefact.

`--no-baseline` skips the AR run when you only want efficiency numbers; TPF for the
baseline is 1.0 by construction in that case, and no losslessness check is possible.
"""

from __future__ import annotations

import argparse
import json
import os

import torch

from src.eval.metrics import RunStats, speedup_table
from src.eval.runner import (
    build_input_ids,
    completion_text,
    generate_autoregressive,
    generate_orthrus,
    load_model,
)
from src.eval.tasks import TASKS, load_task_rows, run_code_sample, score_math


def evaluate_task(model, tokenizer, task, args) -> dict:
    rows = load_task_rows(
        task, limit=None if args.limit is None else args.offset + args.limit,
        hf_path=args.hf_path, hf_config=args.hf_config,
    )
    if args.offset:
        # Skip the first --offset examples (held-out splits that do not overlap --limit).
        rows = (rows.select(range(min(args.offset, len(rows)), len(rows)))
                if hasattr(rows, "select") else list(rows)[args.offset:])
    max_new_tokens = args.max_new_tokens or task.max_new_tokens
    eos_token_id = getattr(model.config, "eos_token_id", None) or tokenizer.eos_token_id

    # passes_per_cycle=2 (diffusion + AR verification) is what makes
    # `acceptance_length` computable; the AR baseline has no cycles.
    # Noise-conditioned checkpoints draft twice per cycle at T > 0 (noise-free pass for
    # the reveal support, then the noise-conditioned pass): 3 passes per cycle.
    noise_cycle = bool(getattr(model.config, "noise_reveal_top_m", None)) and \
        args.temperature >= 1e-5
    orthrus_stats = RunStats("orthrus", passes_per_cycle=3 if noise_cycle else 2)
    baseline_stats = RunStats("autoregressive")
    orthrus_correct = baseline_correct = 0
    identical = mismatched = 0
    samples = []

    if len(rows) and args.warmup_tokens > 0:
        # Untimed warm-up of both decoders (CUDA context, kernel selection, allocator):
        # without it the first timed example runs ~2x slower and biases tok/s.
        warm_ids = build_input_ids(tokenizer, task.build_prompt(rows[0]),
                                   enable_thinking=args.enable_thinking).to(model.device)
        generate_orthrus(model, warm_ids, args.warmup_tokens, temperature=args.temperature,
                         top_k=args.top_k, top_p=args.top_p, num_drafts=args.num_drafts)
        if not args.no_baseline:
            generate_autoregressive(model, warm_ids, args.warmup_tokens,
                                    temperature=args.temperature, top_k=args.top_k,
                                    top_p=args.top_p)

    model._acceptance_log = []          # (accepted, drafted) per cycle, from generate()
    model._tolerant_accepts = []        # T = 0: accepted tokens != verifier argmax, per cycle
    for index, row in enumerate(rows):
        prompt = task.build_prompt(row)
        input_ids = build_input_ids(
            tokenizer, prompt, enable_thinking=args.enable_thinking
        ).to(model.device)
        #print("input_ids: ", input_ids)
        #print(tokenizer.decode(input_ids[0, :], skip_special_tokens=False))
        prompt_len = input_ids.shape[1]

        model._tolerant_details = [] if args.debug_cycles else None
        model._draft_cycles = [] if args.debug_cycles else None
        output_ids, passes, seconds = generate_orthrus(
            model, input_ids, max_new_tokens,
            temperature=args.temperature, top_k=args.top_k, top_p=args.top_p,
            num_drafts=args.num_drafts,
        )
        
        #print(tokenizer.decode(output_ids[0, prompt_len:256], skip_special_tokens=False))
        orthrus_tokens = output_ids.shape[1] - prompt_len
        orthrus_stats.add(orthrus_tokens, passes, seconds)
        orthrus_text = completion_text(tokenizer, output_ids, prompt_len)

        if args.debug_cycles:
            for pos, draft_tok, ver_tok, draft_logit, vals, ids in model._tolerant_details:
                print("позиция:", pos - prompt_len)
                for v, t in zip(vals, ids):
                    print(f"  {v:10.4f}  {t:6d}  {tokenizer.decode([t])!r}")
                print("margin top1-top2:", vals[0] - vals[1])
                print("отставание драфта от max:", vals[0] - draft_logit)
                print("драфтер выбрал:", draft_tok, repr(tokenizer.decode([draft_tok])),
                      " верификатор argmax:", ver_tok, repr(tokenizer.decode([ver_tok])))
            model._tolerant_details = None       

            dec = lambda t: repr(tokenizer.decode([t]))
            out = output_ids[0].tolist()            # итоговый текст Orthrus (для поиска сдвигов)

            # счётчики для T = 0
            ranks, lags = [], []
            # счётчики для T = 1
            rejects = bad_luck = real_err = between = 0
            confident_wrong = tail_sample = 0
            # пропуски / дубли (для обеих температур)
            skips = dups = 0

            for c, rec in enumerate(model._draft_cycles):
                a, n = rec["accepted"], len(rec["draft"])
                if args.debug_cycles:
                    print(f"\nцикл {c}, позиция {rec['pos'] - prompt_len} | принято {a} из {n}")

                if "p" in rec:                                         # ---- T > 0 ----
                    parts = [f"{dec(rec['draft'][i])}(p {rec['p'][i]:.2f} q {rec['q'][i]:.2f})"
                             for i in range(n)]
                    if a < n:
                        parts.insert(a + 1, "||")   # граница: дальше — после отклонённого слова
                    print("  драфт: " + " ".join(parts))
                    if "reject" in rec:
                        r, p, q = rec["reject"], rec["p"][a], rec["q"][a]
                        if args.debug_cycles:
                            print(f"  отклонено {a + 1}-е: {dec(rec['draft'][a])} p={p:.3f} q={q:.3f} "
                                f"→ шанс принять {min(1.0, p / max(q, 1e-8)):.3f}; "
                                f"взамен {dec(rec['next'])}")
                            print("  верификатор топ-5: " + ", ".join(
                                f"{dec(t)} {v:.2f}" for t, v in zip(r["p_ids"], r["p_top"])))
                            print("  драфтер топ-5:     " + ", ".join(
                                f"{dec(t)} {v:.2f}" for t, v in zip(r["q_ids"], r["q_top"])))
                        rejects += 1
                        if p >= 0.1:
                            bad_luck += 1
                        elif p < 0.01:
                            real_err += 1
                            if q >= 0.5:
                                confident_wrong += 1
                            elif q < 0.1:
                                tail_sample += 1
                        else:
                            between += 1

                else:   
                    if args.debug_cycles:                                               # ---- T = 0 ----
                        print("  драфт:       " + " ".join(dec(t) for t in rec["draft"]))
                        print("  верификатор: " + " ".join(dec(t) for t in rec["verify"][:a + 1]))
                    if "reject" in rec:
                        r = rec["reject"]
                        lag = r["top_vals"][0] - r["draft_logit"]
                        ranks.append(r["draft_rank"])
                        lags.append(lag)
                        if args.debug_cycles:
                            print(f"  ошибка на {a + 1}-м токене: драфт {dec(rec['draft'][a])} "
                                f"(логит {r['draft_logit']:.2f}, место {r['draft_rank']}), "
                                f"верификатор {dec(r['top_ids'][0])} ({r['top_vals'][0]:.2f}), "
                                f"отставание {lag:.2f}")
                            print("  топ-5 верификатора: " + ", ".join(
                                f"{dec(t)} {v:.2f}" for t, v in zip(r["top_ids"], r["top_vals"])))

                # пропуск / дубль: совпадает ли отклонённое слово с соседним словом итогового текста
                if "reject" in rec:
                    k = rec["pos"] + a              # абсолютная позиция отклонённого слова
                    tok = rec["draft"][a]
                    if k + 1 < len(out) and tok == out[k + 1]:
                        skips += 1
                    elif k - 1 >= 0 and tok == out[k - 1]:
                        dups += 1

            # ---- итоги ----
            if ranks:
                print(f"\nошибок: {len(ranks)} | драфт был 2-м у верификатора: "
                      f"{sum(x == 2 for x in ranks)} | в топ-5: {sum(x <= 5 for x in ranks)} | "
                      f"дальше топ-5: {sum(x > 5 for x in ranks)} | "
                      f"отставание ≤ 0.25: {sum(l <= 0.25 for l in lags)}")
            if rejects:
                print(f"\nотклонений: {rejects} | неудачный жребий (p ≥ 0.1): {bad_luck} | "
                      f"настоящая ошибка (p < 0.01): {real_err} "
                      f"(из них уверенно неверно, q ≥ 0.5: {confident_wrong}; "
                      f"редкое слово, q < 0.1: {tail_sample}) | между: {between}")
            total_rejects = len(ranks) + rejects
            if total_rejects:
                print(f"сдвиги среди отклонений: пропуск {skips}, дубль {dups} "
                      f"из {total_rejects} ({(skips + dups) / total_rejects:.1%})")
            model._draft_cycles = None

        baseline_text = None
        if not args.no_baseline:
            base_ids, base_passes, base_seconds = generate_autoregressive(
                model, input_ids, max_new_tokens,
                temperature=args.temperature, top_k=args.top_k, top_p=args.top_p,
                eos_token_id=eos_token_id,
            )
            #print(tokenizer.decode(base_ids[0, prompt_len:256], skip_special_tokens=False))
            baseline_stats.add(base_ids.shape[1] - prompt_len, base_passes, base_seconds)
            baseline_text = completion_text(tokenizer, base_ids, prompt_len)


            if args.debug_cycles:
                a = output_ids[0, prompt_len:].tolist()
                b = base_ids[0, prompt_len:].tolist()
                i = next(k for k, (x, y) in enumerate(zip(a, b)) if x != y)  # первый разный токен

                common = output_ids[:, :prompt_len + i]
                with torch.inference_mode():
                    out = model(input_ids=common, use_cache=False)
                logits = out.logits[0, -1].float()
                vals, idxs = logits.topk(5)
                print("позиция:", i)
                for v, t in zip(vals.tolist(), idxs.tolist()):
                    print(f"  {v:10.4f}  {t:6d}  {tokenizer.decode([t])!r}")
                print("margin top1-top2:", (vals[0] - vals[1]).item())
                print("orthrus выбрал:", a[i], " baseline выбрал:", b[i])

            if args.temperature < 1e-5:
                a = output_ids[0, prompt_len:].tolist()
                b = base_ids[0, prompt_len:].tolist()
                if a == b:
                    identical += 1
                else:
                    mismatched += 1

        if task.kind == "math":
            gold = task.gold(row)
            orthrus_correct += int(score_math(orthrus_text, gold))
            if baseline_text is not None:
                baseline_correct += int(score_math(baseline_text, gold))
        elif task.kind == "code" and args.allow_code_execution:
            orthrus_correct += int(
                run_code_sample(task.test_program(row, orthrus_text), args.code_timeout)
            )
            if baseline_text is not None:
                baseline_correct += int(
                    run_code_sample(task.test_program(row, baseline_text), args.code_timeout)
                )

        if args.save_samples:
            samples.append({
                "index": index,
                "prompt": prompt,
                "orthrus": orthrus_text,
                "autoregressive": baseline_text,
            })

        if args.verbose and (index + 1) % args.log_every == 0:
            print(f"  [{task.name}] {index + 1}/{len(rows)} | "
                  f"TPF={orthrus_stats.tpf:.2f}", flush=True)

    num_rows = len(rows)
    scored = task.kind == "math" or (task.kind == "code" and args.allow_code_execution)
    result = {
        "task": task.name,
        "num_samples": num_rows,
        "max_new_tokens": max_new_tokens,
        "temperature": args.temperature,
        "block_size": model.config.block_size,
        "orthrus": orthrus_stats.as_dict(),
    }
    cycles = [(a, d) for a, d in model._acceptance_log]
    model._acceptance_log = None
    tolerant = sum(model._tolerant_accepts)
    model._tolerant_accepts = None
    if args.temperature < 1e-5 and args.greedy_accept_tol > 0:
        accepted = sum(a for a, _ in cycles)
        result["orthrus"]["greedy_accept_tol"] = args.greedy_accept_tol
        result["orthrus"]["tolerant_accepts"] = tolerant
        print(f"  accepted within tol {args.greedy_accept_tol} (not the verifier argmax): "
              f"{tolerant}/{accepted} accepted draft tokens", flush=True)
    if cycles:
        # Survival curve P(L >= i | position i was drafted): where acceptance decays.
        max_depth = max(d for _, d in cycles)
        survival = []
        for i in range(1, max_depth + 1):
            eligible = [a for a, d in cycles if d >= i]
            survival.append(round(sum(a >= i for a in eligible) / len(eligible), 4))
        result["orthrus"]["survival"] = survival
        print("  survival P(L>=i): " + " ".join(f"{v:.2f}" for v in survival[:16])
              + (" ..." if len(survival) > 16 else ""), flush=True)
    if scored:
        result["accuracy_orthrus"] = round(orthrus_correct / max(1, num_rows), 4)
    if not args.no_baseline:
        result["autoregressive"] = baseline_stats.as_dict()
        result["efficiency"] = speedup_table(baseline_stats, orthrus_stats)
        if scored:
            result["accuracy_autoregressive"] = round(baseline_correct / max(1, num_rows), 4)
        if args.temperature < 1e-5:
            result["lossless"] = {
                "identical": identical,
                "mismatched": mismatched,
                "exact_match_rate": round(identical / max(1, identical + mismatched), 4),
            }
    if args.save_samples:
        result["samples"] = samples
    return result


def print_summary(results: list[dict]) -> None:
    print("\n" + "=" * 104)
    print(f"{'task':<18} {'TPF':>7} {'accept':>7} {'TPF x':>7} {'wall x':>8} "
          f"{'acc(orth)':>10} {'acc(AR)':>9} {'lossless':>18}")
    print("-" * 104)
    for entry in results:
        efficiency = entry.get("efficiency", {})
        lossless = entry.get("lossless")
        lossless_text = "n/a"
        if lossless is not None:
            lossless_text = f"{lossless['identical']}/{lossless['identical'] + lossless['mismatched']} exact"
        print(
            f"{entry['task']:<18} "
            f"{entry['orthrus']['tpf']:>7.2f} "
            f"{entry['orthrus'].get('acceptance_length', float('nan')):>7.2f} "
            f"{efficiency.get('tpf_ratio', float('nan')):>7.2f} "
            f"{efficiency.get('wallclock_speedup', float('nan')):>8.2f} "
            f"{entry.get('accuracy_orthrus', float('nan')):>10.3f} "
            f"{entry.get('accuracy_autoregressive', float('nan')):>9.3f} "
            f"{lossless_text:>18}"
        )
    print("=" * 104)


def parse_args():
    p = argparse.ArgumentParser(description="Reproduce Orthrus Table 1 / accuracy tables.")
    p.add_argument("--model-dir", type=str, required=True,
                   help="Local checkpoint dir or hub id, e.g. chiennv/Orthrus-Qwen3-8B.")
    p.add_argument("--tasks", type=str, nargs="+", default=["gsm8k", "math500"],
                   choices=sorted(TASKS), metavar="TASK")
    p.add_argument("--hf-path", type=str, default=None,
                   help="Override the dataset id (single-task runs only).")
    p.add_argument("--hf-config", type=str, default=None,
                   help="Override the dataset config (single-task runs only). For "
                        "livecodebench_v5 this selects the release, e.g. release_v5 "
                        "(cumulative v1..v5) or v5 (that window only).")
    p.add_argument("--limit", type=int, default=None, help="Cap examples per task.")
    p.add_argument("--offset", type=int, default=0,
                   help="Skip the first N examples per task (e.g. a held-out split for "
                        "tuning that does not overlap the --limit examples of the main runs).")
    p.add_argument("--max-new-tokens", type=int, default=None,
                   help="Override the per-task default.")
    p.add_argument("--temperature", type=float, default=0.6,
                   help="Qwen3 thinking-mode default is 0.6. 0 = greedy: enables the "
                        "losslessness check, but thinking traces loop under greedy "
                        "decoding, which inflates TPF -- use it with --limit as a sanity "
                        "check only.")
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--dblast-category-temperature", type=float, default=None,
                   help="DBLAST checkpoints: override Z_T (paper: grid 0.0..1.4, chosen on "
                        "a held-out 10%% split per model and sampling regime).")
    p.add_argument("--fp32-logits-topk", type=int, default=0,
                   help="Recompute the top-K logits in fp32 from the final hidden state "
                        "(Orthrus AND the AR baseline: it is in the model's forward), so "
                        "bf16 rounding of the logits no longer splits near-ties. 0 = off "
                        "(original bf16 logits). Suggested 8.")
    p.add_argument("--greedy-accept-tol", type=float, default=0.0,
                   help="T = 0 only: accept a draft token if its verifier logit is within "
                        "this of the verifier's max logit (bf16 near-ties). 0 = exact "
                        "match, the original rule. Applies to every method run here.")
    p.add_argument("--warmup-tokens", type=int, default=512,
                   help="Untimed warm-up generation before each task (0 disables).")
    p.add_argument("--greedy-branch-drafts", action="store_true",
                   help="Decode a non-DBLAST checkpoint with DBLAST's greedy-branch rule "
                        "(K = 1: argmax draft + stochastic verification), as the paper "
                        "does for its DFlash baselines.")
    p.add_argument("--num-drafts", type=int, default=1,
                   help="Drafts verified as a tree per cycle (stochastic decoding only; "
                        "needs --attn-implementation sdpa or eager).")
    p.add_argument("--block-size", type=int, default=None,
                   help="Override K at inference (Section 5 ablation).")
    p.add_argument("--no-thinking", dest="enable_thinking", action="store_false",
                   help="Thinking mode is the default; this disables it.")
    p.add_argument("--no-baseline", action="store_true",
                   help="Skip the AR run (no speedup or losslessness numbers).")
    p.add_argument("--allow-code-execution", action="store_true",
                   help="Required to score HumanEval/MBPP; runs model output locally.")
    p.add_argument("--code-timeout", type=float, default=10.0)
    p.add_argument("--dtype", type=str, default="bfloat16",
                   choices=["float32", "float16", "bfloat16"])
    p.add_argument("--attn-implementation", type=str, default="sdpa",
                   choices=["sdpa", "eager", "flash_attention_2", "flash_attention_3"])
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--output-dir", type=str, default="results")
    p.add_argument("--save-samples", action="store_true")
    p.add_argument("--verbose", action="store_true", default=True)
    p.add_argument("--debug-cycles", action="store_true",
                   help="Print per-cycle drafts / rejections and the near-tie details.")    
    p.add_argument("--log-every", type=int, default=25)
    args = p.parse_args()
    if (args.hf_path or args.hf_config) and len(args.tasks) > 1:
        raise ValueError(
            "--hf-path / --hf-config apply to a single task; pass one --tasks entry."
        )
    return args


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    model, tokenizer = load_model(
        args.model_dir, dtype=args.dtype,
        attn_implementation=args.attn_implementation,
        device=args.device, block_size=args.block_size,
    )
    if args.greedy_branch_drafts and not getattr(model.config, "dblast_num_categories", None):
        model.config.dblast_num_categories = 1      # DBLAST's decoder with K = 1 (DFlash)
    if args.dblast_category_temperature is not None:
        model.config.dblast_category_temperature = args.dblast_category_temperature
    model.config.greedy_accept_tol = args.greedy_accept_tol
    model.config.logits_fp32_topk = args.fp32_logits_topk
    print(f"Loaded {args.model_dir} | block_size={model.config.block_size} | "
          f"device={model.device} | dtype={args.dtype}")

    results = []
    for task_name in args.tasks:
        print(f"\n=== {task_name} ===", flush=True)
        task = TASKS[task_name]
        if task.kind == "code" and not args.allow_code_execution:
            print(f"  skipping accuracy for {task_name}: pass --allow-code-execution "
                  f"to execute generated programs (efficiency is still measured).")
        elif task.kind == "generation":
            print(f"  {task_name} is efficiency-only: the paper reports it in Table 1 "
                  f"(TPF / speedup) and in no accuracy table. TPF, wall-clock speedup "
                  f"and the losslessness check are still measured.")
        entry = evaluate_task(model, tokenizer, task, args)
        results.append(entry)
        with open(os.path.join(args.output_dir, f"{task_name}.json"), "w") as handle:
            json.dump(entry, handle, indent=2)

    print_summary(results)
    with open(os.path.join(args.output_dir, "summary.json"), "w") as handle:
        json.dump({"model_dir": args.model_dir, "results": results}, handle, indent=2)
    print(f"\nWrote {args.output_dir}/summary.json")


if __name__ == "__main__":
    main()
