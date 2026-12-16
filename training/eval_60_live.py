from pathlib import Path
#!/usr/bin/env python3
"""Evaluate eval_60_stratified.jsonl at high concurrency (default 60 workers) against live Flare server.

Default T=1.0 sampling only (no temperature override). Captures Prometheus /metrics deltas
for exact speculative acceptance rate and average acceptance length, and audits every
completion for HTTP/stream errors, empty outputs, and severe n-gram repetition loops.
"""
import argparse
import concurrent.futures
import json
import re
import time
import urllib.request
from collections import Counter


def fetch_metrics(base_url: str) -> dict[str, float]:
    out: dict[str, float] = {}
    try:
        text = urllib.request.urlopen(f"{base_url}/metrics", timeout=10).read().decode("utf-8", "replace")
    except Exception:
        return out
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 2:
            try:
                out[parts[0]] = float(parts[-1])
            except ValueError:
                pass
    return out


def detect_loop(text: str) -> str | None:
    if len(text) < 400:
        return None
    tail = text[-1200:]
    # Check for 20..200-char exact substring repeating >= 5 times in tail
    for period in (20, 32, 48, 64, 96, 128):
        if len(tail) >= period * 5:
            chunk = tail[-period:]
            if chunk.strip() and tail.count(chunk) >= 5:
                return f"period~{period}_repeats={tail.count(chunk)}"
    # Extreme character collapse (e.g. >80% same non-space char in last 400 chars)
    s = re.sub(r"\s+", "", tail[-400:])
    if len(s) >= 200:
        top_ch, top_n = Counter(s).most_common(1)[0]
        if top_n / len(s) > 0.85:
            return f"char_collapse({top_ch!r}:{top_n}/{len(s)})"
    return None


def run_one(idx: int, item: dict, base_url: str, model: str, max_tokens: int) -> dict:
    msgs = [m for m in item["messages"] if not (m.get("role") == "system" and m.get("content") == "")]
    body: dict = {
        "model": model,
        "messages": msgs,
        "max_tokens": max_tokens,
    }
    if item.get("thinking") is False:
        body["chat_template_kwargs"] = {"thinking": False}
    t0 = time.perf_counter()
    try:
        req = urllib.request.Request(
            f"{base_url}/v1/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        raw = urllib.request.urlopen(req, timeout=300).read().decode("utf-8", "replace")
        d = json.loads(raw)
        ch = d["choices"][0]
        msg = ch["message"]
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        full_text = (reasoning + "\n" + content).strip()
        usage = d.get("usage") or {}
        loop = detect_loop(content) or detect_loop(reasoning)
        return {
            "idx": idx,
            "source_pool": item.get("source_pool", "unknown"),
            "source_id": item.get("source_id", str(idx)),
            "thinking": item.get("thinking"),
            "ok": True,
            "error": None,
            "finish_reason": ch.get("finish_reason"),
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", 0),
            "content_chars": len(content),
            "reasoning_chars": len(reasoning),
            "non_empty": len(full_text) > 0,
            "loop": loop,
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "content_preview": content[:240],
        }
    except Exception as exc:
        return {
            "idx": idx,
            "source_pool": item.get("source_pool", "unknown"),
            "source_id": item.get("source_id", str(idx)),
            "thinking": item.get("thinking"),
            "ok": False,
            "error": repr(exc)[:300],
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--model", default="DeepSeek-V4.1-Flash-1214")
    ap.add_argument("--prompts", default=str(Path(__file__).resolve().parent.parent / "data" / "eval_60_stratified.jsonl"))
    ap.add_argument("--workers", type=int, default=60)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    base_url = f"http://127.0.0.1:{args.port}"
    items = [json.loads(line) for line in open(args.prompts, encoding="utf-8") if line.strip()]
    m_before = fetch_metrics(base_url)
    t0 = time.perf_counter()
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_one, i, it, base_url, args.model, args.max_tokens) for i, it in enumerate(items)]
        for f in concurrent.futures.as_completed(futs):
            results.append(f.result())
    elapsed = time.perf_counter() - t0
    m_after = fetch_metrics(base_url)
    results.sort(key=lambda r: r["idx"])

    deltas = {}
    for k, v in m_after.items():
        if any(tok in k.lower() for tok in ("spec", "accept", "draft", "decode", "round", "token")):
            dv = v - m_before.get(k, 0.0)
            if dv != 0.0:
                deltas[k] = round(dv, 4)

    n_ok = sum(1 for r in results if r["ok"])
    n_non_empty = sum(1 for r in results if r.get("non_empty"))
    n_loops = sum(1 for r in results if r.get("loop"))
    total_comp = sum(r.get("completion_tokens", 0) for r in results if r["ok"])
    by_pool = {}
    for r in results:
        p = r["source_pool"]
        bp = by_pool.setdefault(p, {"total": 0, "ok": 0, "non_empty": 0, "loops": 0, "tokens": 0})
        bp["total"] += 1
        bp["ok"] += int(r["ok"])
        bp["non_empty"] += int(bool(r.get("non_empty")))
        bp["loops"] += int(bool(r.get("loop")))
        bp["tokens"] += r.get("completion_tokens", 0)

    summary = {
        "total": len(results),
        "ok": n_ok,
        "errors": len(results) - n_ok,
        "non_empty": n_non_empty,
        "loops": n_loops,
        "total_completion_tokens": total_comp,
        "wall_seconds": round(elapsed, 2),
        "aggregate_tok_s": round(total_comp / max(elapsed, 1e-6), 1),
        "workers": args.workers,
        "max_tokens": args.max_tokens,
        "by_pool": by_pool,
        "metrics_deltas": deltas,
        "results": results,
    }
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"EVAL60_SUMMARY: {n_ok}/{len(results)} ok, non_empty={n_non_empty}/{len(results)}, loops={n_loops}, comp_tok={total_comp}, wall={elapsed:.1f}s ({total_comp/max(elapsed,1e-6):.1f} agg tok/s)", flush=True)
    print("BY_POOL:", json.dumps(by_pool), flush=True)
    if deltas:
        print("METRICS_DELTAS:", json.dumps(deltas), flush=True)
    for r in results[:5]:
        print(f"  SAMPLE[{r['idx']}:{r['source_pool']}] tok={r.get('completion_tokens')} finish={r.get('finish_reason')} loop={r.get('loop')} preview={r.get('content_preview','')[:100]!r}", flush=True)
    if n_ok != len(results) or n_non_empty != len(results) or n_loops > 0:
        for r in results:
            if not r["ok"] or not r.get("non_empty") or r.get("loop"):
                print("  ISSUE:", r, flush=True)


if __name__ == "__main__":
    main()
