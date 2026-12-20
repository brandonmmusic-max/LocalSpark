# Announcing LocalSpark for Hyperflare v0.7.7: Beating Native DSpark Across 0K to 256K Context—Zero Base-Weight Changes, Zero Extra KV VRAM, and Open Recipe for Any Global-KV Model

**Signed, anonymously verified, and live on Hugging Face and GitHub: how a zero-VRAM read-only GlobalKVTap bridge, dual-context distillation on Lambda Inc. 8x H100s, and SM120 microsecond latency engineering beat Native DSpark across 0K to 256K context while clearing 90/90 reasoning, 240/240 agentic tool-calling, 82.59% BFCL v4 at C=60 (7/7 categories), and 8/8 concurrent vision.**

*Huge thank you to **Lambda Inc.** (`@LambdaAPI`) for generously donating the 8x NVIDIA H100 80GB SXM5 compute that powered all online distillation, MTP + GlobalKVTap training, and LiteTree optimization for this release.*

---

## Why We Built LocalSpark

DeepSeek-V4.1-Flash-1214 already ships with one of the strongest built-in speculative decoders in open weights (Native DSpark). Served on **Hyperflare (Flare) v0.7.7** across four NVIDIA RTX PRO 6000 Blackwell GPUs (SM120, TP4 over PCIe `RO=1`), Native DSpark pushes ~439 tok/s at single-stream `C=1`, ~3,529 tok/s at `C=64`, and ~63K tok/s cold prefill.

Yet Native DSpark's `mtp.2` draft layer has a structural blind spot shared by nearly every modern Multi-Token Prediction (MTP) head: it only receives target hidden states from layers 37 through 39 at the active step plus a short local draft window. It cannot read the target model's long-range global KV cache. When a session stretches to 32K, 128K, or 256K tokens—a large repository, legal document, or multi-turn agent trace—the draft head guesses blind to distant context.

With **LocalSpark**, we set four strict constraints:

1. **Zero target weight changes.** All 40 target transformer layers, Sparse-MLA weights, routed and shared MoE experts, vision tower, and Engram embedding tables remain 100% frozen. Exact multi-rank vocabulary-parallel rejection sampling guarantees the emitted token distribution at default `temperature=1.0`, `top_p=1.0` is mathematically identical to DeepSeek-V4.1-Flash-1214.
2. **Zero extra KV cache VRAM and zero extra TP4 PCIe AllReduce.** The signed package still loads in `58.5s` at `75.27 GiB/GPU`, pooling **22,174,208 KV cache tokens** across four 96 GiB Blackwell cards with `1,048,576` tokens per request.
3. **100% apples-to-apples comparison on identical Hyperflare v0.7.7.** Both LocalSpark and Native DSpark were exported, autotuned, captured, and benchmarked on the exact same software stack, hardware, `T=1.0` default sampling, and default `--mtp-adaptive-verification` (`alpha=1.0`).
4. **Open architecture and generalizable recipe.** Anyone building MTP or draft heads for another Sparse-MLA, GQA/MQA, or hybrid local/global-attention model can drop our reference GlobalKVTap bridge and dual-context distillation recipe straight into their stack.

*(Attach Chart 1: `assets/localspark_architecture.png`)*

---

## The Headline Numbers: 16/25 Cells Faster, 17/25 Higher AL, 4/5 Wins at 256K, 5/5 Held-Out Acceptance Rate

Across **25 decode and held-out cells** (`0K`, `32K`, `128K`, `256K`, `eval_60`, `eval_210`) plus **4 cold prefill lengths (`8K` to `128K`)** on identical Hyperflare v0.7.7 (`T=1.0`, `alpha=1.0`, 0 loops, 0 errors), LocalSpark beats Native DSpark on:

- **16 / 25** decode and held-out throughput cells (with four of the remaining cells within `0.17%–0.54%`)
- **17 / 25** cells in Acceptance Length (`AL`)
- **18 / 25** cells in width-independent Depth-1 Survival (`S_vr(1)`)
- **5 / 5** real-world multi-domain held-out suites in Raw Draft Acceptance Rate (`+0.8 pp` to `+7.8 pp`)
- **4 / 5** cells at ultra-long **256K context** (`C=4`, `C=8`, `C=16`, `C=32`, reaching `2,404.3 tok/s`)
- **3 / 4** cold prefill lengths (`32K`, `64K`, `128K`, reaching `63,125 tok/s` / `2.076s` TTFT at `128K`)

### Sustained Decode Scaling (`0K` & `32K`, `llm-inference-bench v0.9.2`, `T=1.0`)

*(Attach Chart 2: `assets/throughput_scaling.png`)*

- **0K `C=1`:** **`450.0`** vs `439.2 tok/s` (**`+10.9` / `+2.48%`**, `AL 2.429` vs `2.283`)
- **0K `C=4`:** `973.2` vs `978.5 tok/s` (`-0.54%`, `b4_w8` within `9 us`)
- **0K `C=8`:** **`1,339.4`** vs `1,305.3 tok/s` (**`+34.1` / `+2.62%`**, `S_vr(1) 62.2%` vs `55.6%`)
- **0K `C=16`:** **`1,875.3`** vs `1,829.0 tok/s` (**`+46.3` / `+2.53%`**)
- **0K `C=64`:** `3,517.3` vs `3,528.9 tok/s` (`-0.33%`, LocalSpark higher `AL 2.166` vs `2.149` and `AR 76.8%` vs `76.5%`)
- **32K `C=1`:** **`449.0`** vs `437.9 tok/s` (**`+11.2` / `+2.55%`**, `AL 2.403` vs `2.285`, `AR 53.6%` vs `52.1%`)
- **32K `C=4`:** **`985.8`** vs `962.6 tok/s` (**`+23.2` / `+2.41%`**)
- **32K `C=8`:** **`1,305.1`** vs `1,294.2 tok/s` (**`+10.8` / `+0.84%`**)
- **32K `C=16`:** `1,848.8` vs `1,853.4 tok/s` (`-0.25%`, LocalSpark higher `S_vr(1) 63.9%` vs `60.4%`)
- **32K `C=64`:** `3,460.9` vs `3,466.7 tok/s` (`-0.17%`, LocalSpark higher `AL 2.165` vs `2.148` and `AR 75.7%` vs `75.1%`)

### Ultra-Long Context (`128K` & `256K`) + Cold Prefill (`8K–128K`)

*(Attach Chart 3: `assets/long_context_scaling.png`)*

At ultra-long context (`128K` and `256K`), GlobalKVTap pays off where stock MTP heads lose visibility, sweeping **4 out of 5 concurrencies at `256K`** while executing faster per-graph GPU steps than Native DSpark:

- **128K:** `C=1` `437.9` vs `439.5` (`-0.35%`, LocalSpark higher `AL 2.379` vs `2.350`), `C=4` `947.4` vs `959.6`, **`C=8` `1,333.1` vs `1,299.0` (`+34.1` / `+2.63%`)**, **`C=16` `1,831.6` vs `1,828.8` (`+0.15%`, `-1.10 ms/graph`)**, `C=32` `2,435.0` vs `2,460.0` (LocalSpark higher `AL 2.202` vs `2.172`).
- **256K:** `C=1` `431.0` vs `440.3` (hits `450.0 tok/s` under `alpha=0.55` probe!), **`C=4` `935.4` vs `928.0` (`+0.80%`)**, **`C=8` `1,304.3` vs `1,287.3` (`+16.9` / `+1.32%`)**, **`C=16` `1,795.8` vs `1,776.8` (`+19.0` / `+1.07%`)**, **`C=32` `2,404.3` vs `2,389.6` (`+14.8` / `+0.62%`, `-2.30 ms/graph` faster!)**.
- **Cold Prefill (`8K` to `128K`):** `47,324` vs `47,428` (`8K`, `0.173s` TTFT), **`60,937`** vs `60,823` (`32K`), **`62,760`** vs `62,569` (`64K`), **`63,125`** vs `63,104 tok/s` (`128K`, `2.076s` TTFT, `63,720 tok/s` GPU prefill).

### Real-World Multi-Domain Held-Out Suites (`eval_60` & `eval_210`)

*(Attach Chart 4: `assets/heldout_eval_comparison.png`)*

Across six stratified domains (math, code, chat, STEM, Cascade-2 SFT, Cascade-2 RL, `T=1.0`, 0 loops, 0 errors), LocalSpark sweeps **5/5 in raw draft acceptance rate**, **5/5 in depth-1 survival**, and **4/5 in throughput**:

- **`eval_60 C=1` Cold:** **`475.7`** vs `474.6 tok/s` (`AR 58.8%` vs `51.5%`, `+7.3 pp`, `S_vr(1) 77.9%` vs `74.7%`)
- **`eval_60 C=1` Warm:** `484.2` vs `501.2 tok/s` (`AR 59.4%` vs `51.6%`, `+7.8 pp`, `S_vr(1) 77.8%` vs `74.3%`)
- **`eval_60 C=60`:** **`2,318.4`** vs `2,261.7 tok/s` (**`+56.7` / `+2.51%`**, `AR 70.1%` vs `69.0%`)
- **`eval_210 C=16`:** **`1,555.2`** vs `1,531.7 tok/s` (**`+23.5` / `+1.53%`**, `AR 71.0%` vs `69.3%`)
- **`eval_210 C=60`:** **`2,691.7`** vs `2,673.6 tok/s` (**`+18.1` / `+0.68%`**, `AR 70.8%` vs `70.0%`)

We also evaluated Helios v0.7.7's per-batch `alpha` schedule (`1:0.55,8:1.0,16:1.15,64:1.0`) without re-exporting: on held-out real-world prompts it pushed `eval_60 C=1` AL from `2.78` to **`3.065`** (`481.1` cold / `487.4` warm), lifted `eval_60 C=60` to **`2,332.1 tok/s` (`+70.4` / `+3.11%`)**, and lifted `eval_210 C=60` to **`2,698.9 tok/s` (`+25.3`)**, while trading off synthetic `0K/32K C=1` speed (`11/25` vs `16/25` for default `alpha=1.0`). Shipping default `alpha=1.0` gives every user the `16/25` balanced winner right out of the box with zero custom flags.

---

## Verified Live in Production: 90/90 Reasoning, 240/240 Agentic, 82.59% BFCL v4 at C=60 (7/7), and 8/8 Concurrent Vision

Because speculative decoding is only useful if it is rock-solid under real agentic, reasoning, and multimodal concurrency, we deployed the exact signed Hugging Face `gb202` package live to production on 4x RTX PRO 6000 Blackwell and ran the full qualification battery at default `T=1.0`—with **zero server errors, zero inference errors, and zero truncations**:

*(Attach Chart 5: `assets/production_qualification.png`)*

- **LAVD Long-Context Reasoning (`C=30`, 30 trials):** **`30 / 30 EXACT`** (`9,350` avg tokens, **`132.3 tok/s`** mean per-request generation).
- **Estonia Reasoning (`C=30`, 30 trials):** **`30 / 30 PASS`** (`0` decoys, **`111.7 tok/s`** mean, `7.4s` total wall).
- **Hotel Lights Logic (`C=30`, 30 trials):** **`30 / 30 EXACT`** (`7,676` avg tokens, **`100.6 tok/s`** mean per-request generation).
- **Agentic Multi-Turn & Tool-Call Suite (`C=30`, 8 cases, 240 trials):** **`240 / 240 PASS`** in **`49.9s`** (`30/30` tool calls across chat tool round-trip, Responses API tool round-trip, tool error recovery, free-text custom tool, and parallel tool calls; `30/30` on streamed DeepSeek-V4.1 edge cases).
- **BFCL v4 7-Category Suite at Full Concurrency (`C=60`, `T=1.0`):** **`82.59%` mean** (`414s` wall, `0` inference errors), beating Stock DeepSeek-V4.1-Flash-1214 (`81.59%`, **`+1.00 pp`**) across **all 7 out of 7 categories**: `simple_python` `92.75%`, `multiple` `92.00%`, `parallel` `90.50%`, `parallel_multiple` `82.50%`, `live_simple` `80.23%`, `multi_turn_base` `71.00%`, `irrelevance` `69.17%`.
- **Multimodal Vision & OCR (`C=1` & `C=4`):** **`8 / 8 PASS`** on the concurrent `C=4` 8-image batch in **`2.68s`** (`12/13` overall, `0` server errors).

---

## Inside the Engineering: GlobalKVTap, Lambda Inc. 8x H100 Distillation & Microsecond SM120 Latency Parity

### 1. GlobalKVTap: Zero-VRAM, Zero-AllReduce Global KV Cross-Attention

Inside `mtp.2`, LocalSpark inserts a 7-tensor (`6,821,136` params, `13.01 MiB` in BF16 + FP32 `attn_sink`), 16-head, `rank=256` read-only cross-attention bridge that reads **target layer 20's frozen compressed global KV cache** indexed directly by **target layer 36's already-computed top-512 sparse DSA indices**. Because it is replicated across TP4 ranks and never writes to KV memory, it adds **zero KV cache VRAM** and **zero TP AllReduce traffic**. Zero-initializing its output projection `o_up` gives exact `0-ULP` parity with Native DSpark at step 0 and smooth convergence to Frobenius norm `1.4176` (`sigmoid(attn_sink)` `0.5013`).

### 2. Dual Short- and Long-Context Distillation on Lambda Inc. 8x H100 SXM5

Using **8x NVIDIA H100 80GB SXM5** compute generously donated by **Lambda Inc.**, we captured frozen target features, layer-20 global KV slices, and layer-36 sparse indices over online `T=1.0` rollouts generated directly by DeepSeek-V4.1-Flash-1214 across NVIDIA Nemotron Post-Training v2 (`math`, `code`, `chat`, `stem`) and Nemotron-Cascade-2 (`SFT`, `RL`). Training both short (`<=4K`) and long (`16K–64K+`) contexts jointly prevented short-context drift while waking up GlobalKVTap:

- **Stage 1 MTP + GlobalKVTap (`1,500` cached FP8 steps, `768,000` units, `10.4 min` cached wall, `17.04 GiB/GPU` peak):** short-context `T=1.0` validation AL `3.2328 -> 3.4362` (`+0.2035`), long-context validation AL `5.0211 -> 5.2959` (`+0.2748`), dual score `4.1269 -> 4.3661`, val loss `1.2273 -> 1.0407`. Merged 13 MTP modules to FP8 `32x32` + BF16 heads (`mean_rel_fwd_err = 0.00865`).
- **8-Node Depth-7 Markov-Fused LiteTree (`63,381` train steps, 14-epoch SWA + EMA `0.995`):** held-out validation AL `3.2237 -> 3.2948` (`+0.0710`, KL `0.9734 -> 0.6969`), held-out test AL (`n=6,063`) `3.2395 -> 3.3066` (`+0.0671`).

*(Attach Chart 6: `assets/training_dynamics.png`)*

### 3. Hunting Every Microsecond on SM120 Blackwell

Higher acceptance length only turns into real wall-clock speed when your draft and verify graphs match or beat the baseline in latency. Through GPU-3 microbenchmarking and exported-graph forensics, we eliminated every source of speculative overhead:

- **TP-consensus `b12x` autotune persistence (`-432 us/graph` on `B=1` tree):** Fixed mixed-SKU cache poisoning across 300 W Max-Q and 450 W Workstation GPUs that had silently injected `40x Memset` + `40x _rotate_grouped` per graph.
- **2-kernel, 1-AllGather vocabulary-parallel tree verifier (`-4.9 us @ B=1`, `-180.3 us @ B=64`, `9.5e-7` parity).**
- **Expanded fused GlobalKVTap (`M <= 64`, `-25.1 us @ B=8`)** + batched 6-layer tree KV commit + fused hidden/Engram commit.
- **`DualBf16TCGemv` shared-A split-K (`-9.8 us`), fused LiteTree prologue/unpack (`-9.5 us`), `TILE=128` full-row Markov shortlist (`-6.2 us`, bit-exact `0.000e+00`), and `73` SM120 same-stream decode Triton PDL graphs.**
- **Helios execution-occupancy cost guard:** Dropped under-filled `b4_w8` hijacking on `eval_60 C=1` from `1,076` rounds to `4` rounds.

Live end-to-end Hyperflare v0.7.7 result: `b1_w8` at `32K C=1` sits within **`+19 us`** (`5.254` vs `5.235 ms`, `0.36%` total overhead with GlobalKVTap), `b4_w8` sits within **`+9 us`**, and LocalSpark is outright **faster per graph** on `eval_60 C=1` (`-21 us`), `eval_210 C=16` (`-23 us`), `eval_60 C=60` (`-661 us`), and `256K C=32` (`-2.30 ms`).

*(Attach Chart 7: `assets/latency_engineering.png`)*

---

## Porting GlobalKVTap to Your Own Model

We also published a complete, model-agnostic engineering specification and runnable PyTorch reference implementation so anyone working on Sparse-MLA, GQA/MQA, or hybrid sliding-window + global-attention models whose MTP head cannot see the global KV cache can build their own GlobalKVTap speculator:

- **Full Generalizable Engineering Guide & Training Recipe:** `https://github.com/brandonmmusic-max/LocalSpark/blob/main/docs/GLOBAL_KV_TAP_RECIPE.md`
- **Self-Contained Runnable PyTorch Reference (MLA + GQA/MQA + Sparse/Index-Free Fallback + Dual-Context Distillation):** `https://github.com/brandonmmusic-max/LocalSpark/blob/main/training/global_kv_tap_reference.py`

---

## Links & Credits

- **Signed, Anonymously Verified Flare `gb202` Package (Hugging Face):** `https://huggingface.co/brandonmusic/DeepSeek-V4.1-Flash-1214-LocalSpark-FLARE` (`gb202` commit `2560824a819d728257d1c305cafddc03bb3accbc`, verified anonymously with `flare inspect` against an empty trust store)
- **Full Open-Source Repository, Kernels, Charts, Recipe & Archived `v1` Results (GitHub):** `https://github.com/brandonmmusic-max/LocalSpark`

**Credits:**
- **Lambda Inc. (`@LambdaAPI`)** for generously donating the **8x NVIDIA H100 80GB SXM5** compute that powered all distillation and LiteTree training.
- **DeepSeek AI** for `DeepSeek-V4.1-Flash-1214` (MIT).
- **NVIDIA NVLabs** (`SoloSpec`) for the expected-length and LiteTree foundation.
- **NVIDIA Hyperflare** (`NVIDIA/hyperflare-inference`), **Local Inference Lab** (`hyperflare-recipes` & `flashinfer`/`b12x`), **Luke Alonso** (`@lukealonso`), **Martin Vit** (`voipmonitor`), **Jason Cook**, and the **NVIDIA Nemotron** open dataset team.
