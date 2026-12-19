# LocalSpark on Hyperflare v0.7.7: Beating Native DSpark Across 0K to 256K Context Without Changing a Single Base Weight

**A deep dive into zero-VRAM global KV cross-attention, dual-context distillation on Lambda Labs 8x H100s, SM120 microsecond latency engineering, and a full 25-cell apples-to-apples head-to-head on 4x RTX PRO 6000 Blackwell.**

*Huge thank you to **Lambda Labs** (`@LambdaAPI`) for generously donating the 8x NVIDIA H100 80GB SXM5 compute that powered all online distillation, MTP + GlobalKVTap training, and LiteTree optimization for this release.*

---

## The Goal: Beat Native DSpark on the Exact Same Engine, Losslessly

DeepSeek-V4.1-Flash-1214 ships with a remarkably strong built-in speculative decoder (Native DSpark). When served on **Hyperflare (Flare) v0.7.7** across four NVIDIA RTX PRO 6000 Blackwell GPUs (SM120, TP4 over PCIe `RO=1`), Native DSpark already pushes ~439 tok/s at single-stream `C=1`, ~3,529 tok/s at `C=64`, and ~63K tok/s cold prefill.

The challenge we set for **LocalSpark** was straightforward and unforgiving:

1. **Zero changes to the 40-layer target model, vision tower, or Engram tables.** Exact multi-rank vocabulary-parallel rejection sampling guarantees the output distribution at default `temperature=1.0`, `top_p=1.0` is mathematically identical to DeepSeek-V4.1-Flash-1214.
2. **Zero extra KV cache VRAM and zero extra TP4 PCIe AllReduce traffic.** Every microsecond on PCIe TP4 matters; we still pool **22,174,208 KV cache tokens** across 4x 96 GiB GPUs (`75.27 GiB/GPU` loaded, `58.5s` NVMe boot).
3. **100% apples-to-apples comparison on identical Hyperflare v0.7.7.** Both LocalSpark and Native DSpark exported, autotuned, captured, and benchmarked on the exact same software stack, exact same hardware, exact same `T=1.0` default sampling, and exact same `--mtp-adaptive-verification` (`alpha=1.0`) serving flags.

Across **25 decode and held-out cells** (`0K`, `32K`, `128K`, `256K`, `eval_60`, and `eval_210`) plus **4 cold prefill lengths (`8K` to `128K`)**, LocalSpark wins:

- **16 / 25** decode and held-out throughput cells (with 4 of the remaining cells within `0.17%–0.54%`)
- **17 / 25** cells in Acceptance Length (`AL`)
- **18 / 25** cells in width-independent Depth-1 Survival (`S_vr(1)`)
- **5 / 5** real-world held-out suites in Raw Draft Acceptance Rate (`+0.8 pp` to `+7.8 pp`)
- **4 / 5** cells at ultra-long **256K context** (`C=4`, `C=8`, `C=16`, and `C=32`, up to `2,404.3 tok/s`)
- **3 / 4** cold prefill lengths (`32K`, `64K`, and `128K`, hitting `63,125 tok/s` / `2.076s` TTFT at `128K`)

*(Attach Chart 1: `assets/localspark_architecture.png`)*

---

## Why Stock MTP Heads Hit a Wall—and How GlobalKVTap Breaks Through

Native DSpark's `mtp.2` draft layer only sees target hidden states from layers 37–39 at the active step plus a short local draft window. When a model is 32K, 128K, or 256K tokens deep into a repository, technical document, or multi-turn coding session, the draft head is effectively blind to long-range context.

**LocalSpark's GlobalKVTap** fixes this without allocating a single extra byte of KV cache or adding a single PCIe collective:

- Inside `mtp.2`, a lightweight **16-head, `rank=256` read-only cross-attention bridge** attends directly into **target layer 20's frozen compressed global KV cache** (`head_dim=512`, `qk_rope_head_dim=64`, YaRN `compress_rope_theta=160000`).
- Instead of computing a new sparse index, GlobalKVTap reuses **target layer 36's already-computed top-512 sparse DSA indices** in-place.
- Its output projection `o_up` is zero-initialized for exact 0-ULP parity with Native DSpark at step 0, and converges smoothly to Frobenius norm `1.4176` (`attn_sink_mean = 0.5013`) during online distillation.
- Paired with an **8-node, depth-7 Markov-fused LiteTree head** (`8.23M` parameters, 17 tensors, trained with 14-epoch SWA + EMA `0.995`), LocalSpark blends GlobalKVTap's long-range awareness with Markov-coupled tree proposals.

---

## Training on Donated Lambda Labs 8x H100 SXM5 Compute

None of the dual-context scaling in this release would have been possible without **Lambda Labs** donating an **8x NVIDIA H100 80GB SXM5** node.

Rather than training solely on short prompts (which starves GlobalKVTap) or solely on long prompts (which sacrifices short-context acceptance), we trained with a **dual short- and long-context cached FP8 online distillation pipeline** over rollouts generated directly by frozen DeepSeek-V4.1-Flash-1214 across NVIDIA Nemotron Post-Training v2 (`math`, `code`, `chat`, `stem`) and Nemotron-Cascade-2 (`SFT`, `RL`):

- **Stage 1 MTP + GlobalKVTap Distillation (`1,500` steps, `768,000` training units, `10.4` min cached wall time, `17.04 GiB/GPU` peak):**
  - Short-context `T=1.0` validation AL: **`3.2328 -> 3.4362`** (`+0.2035` tokens/step)
  - Long-context validation AL: **`5.0211 -> 5.2959`** (`+0.2748` tokens/step)
  - Dual validation score: **`4.1269 -> 4.3661`** (`+0.2392` tokens/step)
  - Validation loss: **`1.2273 -> 1.0407`** (`-15.2%`)
- **MTP FP8 Merge:** 13 MTP modules merged to FP8 `32x32` + BF16 heads + 7 GlobalKVTap tensors (`mean_rel_fwd_err = 0.00865`).
- **8-Node Depth-7 LiteTree Training (`63,381` train steps, `4,702` val steps, `6,063` held-out test steps):**
  - Held-out validation AL: **`3.2237 -> 3.2948`** (`+0.0710`, SWA best epoch 10, KL `0.9734 -> 0.6969`)
  - Held-out test AL (`n=6,063`): **`3.2395 -> 3.3066`** (`+0.0671`, SE `0.0244`)

*(Attach Chart 6: `assets/training_dynamics.png`)*

---

## The Hidden Battle: Eliminating Every Microsecond of SM120 Speculative Overhead

Higher acceptance length means nothing if your draft head costs `400 us` more per graph than the baseline. During our initial integration, we ran a systematic GPU-level forensic audit on an RTX PRO 6000 Blackwell and hunted down every microsecond separating LocalSpark from Native DSpark:

1. **The Mixed-SKU `b12x` Cache-Poisoning Bug (`-432 us/graph` on `B=1` tree):** On heterogeneous 300 W Max-Q + 450 W Workstation GPUs, a noisy rank-2 autotune win persisted a `split_k=4` GEMV configuration last-writer-wins across ranks, silently injecting `40x Memset` + `40x _rotate_grouped` kernels into every captured `B=1` tree graph. Fixing `b12x` with TP-consensus tuning persistence, non-leader overwrite blocking, and a small-`M` `split_k > 1` graph-capture penalty eliminated the entire regression cleanly.
2. **2-Kernel, 1-AllGather Vocabulary-Parallel Tree Verifier (`-4.9 us` at `B=1`, `-180.3 us` at `B=64`, `9.5e-7` parity):** Collapsed multi-pass vocabulary-parallel verification into two kernels and a single AllGather.
3. **Expanded Fused GlobalKVTap (`M <= 64`) (`-25.1 us` at `B=8`):** Extended the fused tap path from `M <= 16` up to `M <= 64`, paired with batched 6-layer tree KV commit and fused hidden/Engram commit.
4. **Micro-Kernel Fusions (`-25.5 us` combined at `B=1`, bit-exact):** `DualBf16TCGemv` shared-A split-K (`-9.8 us`), fused LiteTree prologue + unpack/confidence epilogue (`-9.5 us`), and `TILE=128` full-row Markov shortlist (`-6.2 us`, `0.000e+00` max error), plus `73` SM120 same-stream decode Triton PDL graphs.
5. **Helios Execution-Occupancy Cost Guarding (`hyperflare-inference` `c8566a6c`):** Stopped under-filled larger buckets from backward-clamping and hijacking single-stream decode, cutting `b4_w8` leakage on `eval_60 C=1` from `1,076` rounds down to `4` rounds.

The live end-to-end Hyperflare v0.7.7 result? **Microsecond parity—and outright latency wins on larger graphs:**

- `b1_w8` (`32K C=1`): `5.254 ms` vs `5.235 ms` (**`+19 us`**, just `0.36%` total overhead including GlobalKVTap!)
- `b1_w8` (`eval_60 C=1 cold`): **`5.622 ms`** vs `5.644 ms` (**`-21 us` faster** than Native DSpark!)
- `b4_w8` (`0K C=4`): `9.315 ms` vs `9.306 ms` (**`+9 us`**, `0.10%` parity!)
- `b16_w8` (`eval_210 C=16`): **`22.511 ms`** vs `22.534 ms` (**`-23 us` faster**!)
- `b64_w8` (`eval_60 C=60`): **`41.754 ms`** vs `42.415 ms` (**`-661 us` faster**!)
- `256K C=32` average graph: **`24.433 ms`** vs `26.733 ms` (**`-2.30 ms` faster**!)

*(Attach Chart 5: `assets/latency_engineering.png`)*

---

## Full Apples-to-Apples Results on Hyperflare v0.7.7 (`T=1.0`, `alpha=1.0`)

### 0K & 32K Sustained Decode (`llm-inference-bench v0.9.2`)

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

### 128K & 256K Ultra-Long-Context Decode + Cold Prefill (`8K–128K`)

*(Attach Chart 3: `assets/long_context_scaling.png`)*

At ultra-long context (`128K` and `256K`), GlobalKVTap pays off where stock MTP heads struggle most, sweeping **4 out of 5 concurrencies at `256K`**:

- **128K:** `C=1` `437.9` vs `439.5` (`-0.35%`, LocalSpark higher `AL 2.379` vs `2.350`), `C=4` `947.4` vs `959.6`, **`C=8` `1,333.1` vs `1,299.0` (`+34.1` / `+2.63%`)**, **`C=16` `1,831.6` vs `1,828.8` (`+0.15%`, `-1.10 ms/graph`)**, `C=32` `2,435.0` vs `2,460.0` (LocalSpark higher `AL 2.202` vs `2.172`).
- **256K:** `C=1` `431.0` vs `440.3` (reaches `450.0 tok/s` under `alpha=0.55` probe!), **`C=4` `935.4` vs `928.0` (`+0.80%`)**, **`C=8` `1,304.3` vs `1,287.3` (`+16.9` / `+1.32%`)**, **`C=16` `1,795.8` vs `1,776.8` (`+19.0` / `+1.07%`)**, **`C=32` `2,404.3` vs `2,389.6` (`+14.8` / `+0.62%`, `-2.30 ms/graph`)**.
- **Cold Prefill (`8K` to `128K`):** `47,324` vs `47,428` (`8K`, `0.173s` TTFT), **`60,937`** vs `60,823` (`32K`), **`62,760`** vs `62,569` (`64K`), **`63,125`** vs `63,104 tok/s` (`128K`, `2.076s` TTFT, `63,720 tok/s` GPU prefill).

### Real-World Held-Out Suites (`eval_60` & `eval_210` across 6 Domains)

*(Attach Chart 4: `assets/heldout_eval_comparison.png`)*

Across stratified real-world prompts covering math, code, chat, STEM, Cascade-2 SFT, and Cascade-2 RL (`T=1.0`, 0 errors, 0 loops), LocalSpark wins **5/5 in raw draft acceptance rate**, **5/5 in depth-1 survival**, and **4/5 in throughput**:

- **`eval_60 C=1` Cold:** **`475.7`** vs `474.6 tok/s` (`AR 58.8%` vs `51.5%`, `+7.3 pp`, `S_vr(1) 77.9%` vs `74.7%`)
- **`eval_60 C=1` Warm:** `484.2` vs `501.2 tok/s` (`AR 59.4%` vs `51.6%`, `+7.8 pp`, `S_vr(1) 77.8%` vs `74.3%`)
- **`eval_60 C=60`:** **`2,318.4`** vs `2,261.7 tok/s` (**`+56.7 tok/s` / `+2.51%`**, `AR 70.1%` vs `69.0%`)
- **`eval_210 C=16`:** **`1,555.2`** vs `1,531.7 tok/s` (**`+23.5 tok/s` / `+1.53%`**, `AR 71.0%` vs `69.3%`)
- **`eval_210 C=60`:** **`2,691.7`** vs `2,673.6 tok/s` (**`+18.1 tok/s` / `+0.68%`**, `AR 70.8%` vs `70.0%`)

We also tested Helios v0.7.7's per-batch `alpha` schedule (`1:0.55,8:1.0,16:1.15,64:1.0`) without re-exporting: on real-world held-out prompts it pushed `eval_60 C=1` AL from `2.78` to **`3.065`** (`481.1` cold / `487.4` warm), lifted `eval_60 C=60` to **`2,332.1 tok/s` (`+70.4` / `+3.11%`)**, and lifted `eval_210 C=60` to **`2,698.9 tok/s` (`+25.3`)**, though it routed synthetic `0K/32K` `C=1` prompts into heavier `b1_w6` trees (`11/25` wins overall vs `16/25` for default `alpha=1.0`). Shipping default `alpha=1.0` means anyone on stock Hyperflare v0.7.7 gets the balanced `16/25` winner out of the box with zero custom flags.

---

## Try It Today (Signed, Anonymously Verified, Open Source)

- **Signed Flare `gb202` Checkpoint (Hugging Face):** `https://huggingface.co/brandonmusic/DeepSeek-V4.1-Flash-1214-LocalSpark-FLARE`
  - Branch `gb202` commit `2560824a819d728257d1c305cafddc03bb3accbc`, anonymously verified (`verified=True`) against an empty trust store with both Hyperflare v0.7.7 and stock `flare inspect`.
- **Full Code, Kernels, Training Recipe, Charts & Archived `v1` Results (GitHub):** `https://github.com/brandonmmusic-max/LocalSpark`

### Credits

- **Lambda Labs (`@LambdaAPI`)** for generously donating the **8x NVIDIA H100 80GB SXM5** compute that made this training and distillation run possible.
- **DeepSeek AI** for `DeepSeek-V4.1-Flash-1214` (MIT).
- **NVIDIA NVLabs** (`SoloSpec`) for the expected-length and LiteTree foundation.
- **NVIDIA Hyperflare** (`NVIDIA/hyperflare-inference`), **Local Inference Lab** (`hyperflare-recipes` & `flashinfer`/`b12x`), **Luke Alonso** (`@lukealonso`), **Martin Vit** (`voipmonitor`), **Jason Cook**, and the **NVIDIA Nemotron** open dataset team.
