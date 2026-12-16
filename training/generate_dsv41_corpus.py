#!/usr/bin/env python3
"""DPxTP on-policy greedy corpus generator for DeepSeek-V4.1-Flash-1214 using vLLM SM100/SM103.

Renders prompts with DeepSeek-V4.1's authoritative encoding (`encoding/encoding.py` in the model
directory when present, else tokenizer.apply_chat_template), assigns thinking_mode deterministically
from SHA-256(messages) (default 50% thinking / 50% chat), supports single or mixed reasoning effort
budgets (e.g., 75, 100, or 75,100), decodes greedily (temperature=0.0) in raw token-ID mode with no
reasoning/tool parsers, and writes pre-tokenized SoloSpec JSONL records:
    {"prompt_ids": [...], "completion_ids": [...], "source_id": ..., "thinking": bool,
     "reasoning_effort": int|None, "finish_reason": str}

Mask token policy:
  - Stage 2 (One-Pass SoloSpec on layers.0..39) uses unused placeholder ID 128798 (<｜place▁holder▁no▁798｜>).
  - Stage 1 (SoloDSpark on mtp.0..2) uses DeepSeek's native dspark_noise_token_id 128799 (<｜System｜>).
  - Only completions containing 128798 or 128799 are dropped (prompts naturally contain <｜System｜>=128799).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

from transformers import AutoTokenizer

MIN_PROMPT_TOKENS = 8
MIN_COMPLETION_TOKENS = 128
EOS_ID = 1                # <｜end▁of▁sentence｜>
THINK_END_ID = 128822     # </think>
SOLOSPEC_MASK_ID = 128798 # <｜place▁holder▁no▁798｜> (unused in prompts and completions)
DSPARK_MASK_ID = 128799   # <｜System｜> (native dspark_noise_token_id; allowed in prompts, forbidden in completions)


def _msg_hash_u64(messages: list[dict]) -> tuple[int, int]:
    digest = hashlib.sha256(
        json.dumps(messages, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).digest()
    return int.from_bytes(digest[:8], "big"), int.from_bytes(digest[8:16], "big")


def _load_encoder(model_dir: Path):
    enc_dir = model_dir / "encoding"
    if (enc_dir / "encoding.py").is_file():
        sys.path.insert(0, str(enc_dir))
        import encoding as ds_enc
        return ds_enc
    return None


def _render_prompt_ids(
    messages: list[dict],
    thinking: bool,
    tokenizer,
    ds_enc,
    reasoning_effort: int,
    tools=None,
) -> list[int] | None:
    try:
        if ds_enc is not None:
            msgs = copy.deepcopy(messages)
            if tools:
                if msgs and msgs[0].get("role") == "system":
                    msgs[0]["tools"] = tools
                else:
                    msgs = [{"role": "system", "content": "", "tools": tools}] + msgs
            mode = "thinking" if thinking else "chat"
            prompt_str, _ = ds_enc.encode_messages(
                msgs,
                thinking_mode=mode,
                reasoning_effort=reasoning_effort if thinking else None,
                return_multi_modal_data=True,
            )
            return list(ds_enc.tokenize_prompt(prompt_str, tokenizer))
        kwargs = dict(
            add_generation_prompt=True,
            thinking_mode="thinking" if thinking else "chat",
            reasoning_effort=reasoning_effort,
            return_dict=True,
        )
        if tools:
            kwargs["tools"] = tools
        rendered = tokenizer.apply_chat_template(messages, **kwargs)
        return list(rendered["input_ids"])
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, help="Local DeepSeek-V4.1-Flash-1214 checkpoint directory.")
    ap.add_argument("--prompts", required=True, help="Input prompts JSONL.")
    ap.add_argument("--output-dir", required=True, help="Output shard directory.")
    ap.add_argument("--dp-rank", type=int, default=0, help="Data-parallel replica index.")
    ap.add_argument("--dp-size", type=int, default=4, help="Number of data-parallel replicas.")
    ap.add_argument("--tp-size", type=int, default=2, help="Tensor-parallel degree per replica.")
    ap.add_argument("--thinking-fraction", type=float, default=0.5)
    ap.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (0.0=greedy; 1.0=DeepSeek-V4.1 default).")
    ap.add_argument("--top-p", type=float, default=1.0, help="Nucleus top_p (used when temperature > 0).")
    ap.add_argument(
        "--reasoning-effort",
        type=str,
        default="100",
        help="Single effort int (e.g. 75 or 100) or comma-separated list (e.g. 75,100) for thinking prompts.",
    )
    ap.add_argument("--max-prompt-tokens", type=int, default=4096)
    ap.add_argument("--max-new-tokens", type=int, default=4096)
    ap.add_argument("--max-num-seqs", type=int, default=256)
    ap.add_argument("--max-num-batched-tokens", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=1024, help="Prompts submitted per vLLM generate() chunk.")
    ap.add_argument("--target-tokens", type=int, default=37_500_000, help="Stop shard after this many completion tokens.")
    ap.add_argument("--max-prompts", type=int, default=0, help="Optional cap on loaded prompts (for fast probes; 0=all).")
    ap.add_argument("--max-seconds", type=float, default=0.0, help="Optional time cap after engine load (0=unlimited).")
    ap.add_argument(
        "--attention-backend",
        type=str,
        default="auto",
        help="auto (SM100/SM103 default MegaAttn), FLASHINFER_MLA_SPARSE_DSV41, FLASHMLA_MEGA_ATTN_DSV41, or FLASHMLA_SPARSE_DSV41.",
    )
    ap.add_argument("--kv-cache-dtype", type=str, default="fp8", help="fp8 or auto.")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    ap.add_argument(
        "--enable-dspark",
        action="store_true",
        help="Enable native lossless DSpark speculative decoding.",
    )
    ap.add_argument("--num-spec-tokens", type=int, default=5)
    ap.add_argument("--print-samples", type=int, default=0, help="Decode and print N sample outputs for sanity check.")
    args = ap.parse_args()

    efforts = [int(x.strip()) for x in args.reasoning_effort.split(",") if x.strip()]
    assert efforts and all(1 <= e <= 100 for e in efforts), f"Invalid reasoning_effort: {args.reasoning_effort}"

    model_dir = Path(args.model)
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    ds_enc = _load_encoder(model_dir)
    print(
        f"[dp{args.dp_rank}] encoder={'encoding/encoding.py' if ds_enc else 'chat_template.jinja'} "
        f"dp={args.dp_rank}/{args.dp_size} tp={args.tp_size} efforts={efforts} "
        f"temp={args.temperature} top_p={args.top_p} "
        f"attn={args.attention_backend} kv={args.kv_cache_dtype} dspark={args.enable_dspark}",
        flush=True,
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shard_path = out_dir / f"shard_{args.dp_rank:05d}.jsonl"
    done_source_ids: set[str] = set()
    written = total_comp_tokens = thinking_count = think_closed_count = 0
    if shard_path.is_file():
        with shard_path.open("r", encoding="utf-8") as existing_f:
            for line in existing_f:
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                sid = str(rec.get("source_id", ""))
                if sid:
                    done_source_ids.add(sid)
                written += 1
                comp = rec.get("completion_ids") or ()
                total_comp_tokens += len(comp)
                if rec.get("thinking"):
                    thinking_count += 1
                    if THINK_END_ID in comp:
                        think_closed_count += 1
        print(
            f"[dp{args.dp_rank}] resumed from {shard_path}: existing={written} "
            f"tokens={total_comp_tokens/1e6:.2f}M done_ids={len(done_source_ids)}",
            flush=True,
        )

    # Load and pre-render this DP replica's prompts.
    prompts = []
    t_prep = time.time()
    with open(args.prompts, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i % args.dp_size != args.dp_rank or not line.strip():
                continue
            row = json.loads(line)
            sid = str(row.get("source_id", i))
            if sid in done_source_ids:
                continue
            msgs = row["messages"]
            if msgs and msgs[-1]["role"] == "assistant":
                msgs = msgs[:-1]
            h0, h1 = _msg_hash_u64(msgs)
            thinking = (h0 / 2**64) < args.thinking_fraction
            effort = efforts[h1 % len(efforts)] if thinking else None
            ids = _render_prompt_ids(
                msgs,
                thinking,
                tokenizer,
                ds_enc,
                effort if effort is not None else efforts[0],
                tools=row.get("tools"),
            )
            if ids is None:
                continue
            if MIN_PROMPT_TOKENS <= len(ids) <= args.max_prompt_tokens and SOLOSPEC_MASK_ID not in ids:
                prompts.append((sid, thinking, effort, ids))
                if args.max_prompts > 0 and len(prompts) >= args.max_prompts:
                    break
    print(
        f"[dp{args.dp_rank}] {len(prompts)} prompts ready in [{MIN_PROMPT_TOKENS}, {args.max_prompt_tokens}] "
        f"tokens ({time.time() - t_prep:.1f}s)",
        flush=True,
    )

    from vllm import LLM, SamplingParams, TokensPrompt

    llm_kwargs = dict(
        model=str(model_dir),
        tokenizer_mode="deepseek_v41",
        tensor_parallel_size=args.tp_size,
        max_model_len=args.max_prompt_tokens + args.max_new_tokens,
        max_num_seqs=args.max_num_seqs,
        kv_cache_dtype=args.kv_cache_dtype,
        engram_config={"cpu_offload": True},
        kernel_config={"enable_flashinfer_autotune": False},
        gpu_memory_utilization=args.gpu_memory_utilization,
        disable_log_stats=False,
    )
    if args.max_num_batched_tokens is not None:
        llm_kwargs["max_num_batched_tokens"] = args.max_num_batched_tokens
    if args.attention_backend and args.attention_backend.lower() != "auto":
        attn_cfg = {"backend": args.attention_backend}
        if args.attention_backend == "FLASHINFER_MLA_SPARSE_DSV41":
            attn_cfg["indexer_kv_dtype"] = "mxfp4"
            attn_cfg["indexer_sparse_logits"] = True
        llm_kwargs["attention_config"] = attn_cfg
    if args.enable_dspark:
        llm_kwargs["speculative_config"] = {
            "method": "dspark",
            "num_speculative_tokens": args.num_spec_tokens,
        }

    t_init = time.time()
    llm = LLM(**llm_kwargs)
    print(f"[dp{args.dp_rank}] vLLM engine initialized in {time.time() - t_init:.1f}s", flush=True)

    params = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p if args.temperature > 0.0 else 1.0,
        max_tokens=args.max_new_tokens,
        stop_token_ids=[EOS_ID],
        skip_special_tokens=False,
        detokenize=False,
    )

    t0 = time.time()
    run_comp_tokens = 0
    run_prompt_tokens = 0
    run_comp_lens: list[int] = []
    printed = 0

    with shard_path.open("a", encoding="utf-8") as out_f:
        for start in range(0, len(prompts), args.batch_size):
            if total_comp_tokens >= args.target_tokens:
                break
            if args.max_seconds > 0 and (time.time() - t0) >= args.max_seconds:
                break
            chunk = prompts[start : start + args.batch_size]
            t_batch = time.time()
            results = llm.generate([TokensPrompt(prompt_token_ids=p[3]) for p in chunk], params, use_tqdm=False)
            batch_dt = max(time.time() - t_batch, 1e-6)
            batch_comp_tokens = 0
            batch_dropped_short = 0
            batch_dropped_mask = 0
            for (source_id, thinking, effort, prompt_ids), res in zip(chunk, results):
                out = res.outputs[0]
                comp = list(out.token_ids)
                if comp and comp[-1] == EOS_ID:
                    comp.pop()
                if len(comp) < MIN_COMPLETION_TOKENS:
                    batch_dropped_short += 1
                    continue
                if SOLOSPEC_MASK_ID in comp or DSPARK_MASK_ID in comp:
                    batch_dropped_mask += 1
                    continue
                rec = {
                    "prompt_ids": prompt_ids,
                    "completion_ids": comp,
                    "source_id": source_id,
                    "thinking": thinking,
                    "reasoning_effort": effort,
                    "temperature": args.temperature,
                    "finish_reason": out.finish_reason,
                }
                out_f.write(json.dumps(rec) + "\n")
                written += 1
                total_comp_tokens += len(comp)
                run_comp_tokens += len(comp)
                run_prompt_tokens += len(prompt_ids)
                batch_comp_tokens += len(comp)
                run_comp_lens.append(len(comp))
                if thinking:
                    thinking_count += 1
                    if THINK_END_ID in comp:
                        think_closed_count += 1
                if printed < args.print_samples:
                    printed += 1
                    head_txt = tokenizer.decode(comp[:120], skip_special_tokens=False)
                    tail_txt = tokenizer.decode(comp[-80:], skip_special_tokens=False)
                    print(
                        f"[dp{args.dp_rank} SAMPLE {printed}] sid={source_id} thinking={thinking} "
                        f"effort={effort} len={len(comp)} finish={out.finish_reason}\n"
                        f"  HEAD: {head_txt!r}\n  TAIL: {tail_txt!r}",
                        flush=True,
                    )
            out_f.flush()
            elapsed = max(time.time() - t0, 1e-6)
            med_len = statistics.median(run_comp_lens) if run_comp_lens else 0
            mean_len = (sum(run_comp_lens) / len(run_comp_lens)) if run_comp_lens else 0
            print(
                f"[dp{args.dp_rank}] records={written} total={total_comp_tokens/1e6:.2f}M "
                f"batch_tok/s={batch_comp_tokens/batch_dt:.0f} avg_tok/s={run_comp_tokens/elapsed:.0f} "
                f"mean_len={mean_len:.0f} med_len={med_len:.0f} "
                f"thinking={thinking_count}/{written} (closed={think_closed_count}) "
                f"dropped_short={batch_dropped_short} dropped_mask={batch_dropped_mask}",
                flush=True,
            )


if __name__ == "__main__":
    main()
