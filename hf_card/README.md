---
base_model: deepseek-ai/DeepSeek-V4.1-Flash-1214
base_model_relation: adapter
license: apache-2.0
pipeline_tag: image-text-to-text
tags:
- flare
- hyperflare
- localspark
- speculative-decoding
- mxfp4
- csf
- nvfp4
- fp8
- mxfp8
- moe
- tensor-parallel
- gb202
- conversational
- vision
---

# DeepSeek-V4.1-Flash-1214 LocalSpark v4 for Flare

This repository publishes a prepared, signed, and anonymously verified **Hyperflare (Flare) v0.7.7** runtime package for **DeepSeek-V4.1-Flash-1214** equipped with the **LocalSpark v4** lossless speculative decoder (`gb202-tp4-202612201558`, `gb202` commit `0577c56a3812192b7406df094ea063be3b2735e4`, `core_sha256` `93e651100c5b759250d8e466af165cbcb2d47708c86ffedea5fe02e89be833a0`, `196` companions verified against an empty trust store on both `v0.7.7` and stock `flare inspect`), built for four-GPU tensor-parallel serving on NVIDIA RTX PRO 6000 Blackwell (`gb202`, SM120) GPUs. Flare is a native Rust inference runtime (`NVIDIA/hyperflare-inference`). Each hardware revision contains prepared weights, compiled SM120 CUDA kernels, captured execution graphs (`137` graphs/rank, `548` uploaded graphs total, including `73` SM120 same-stream decode Triton PDL graphs/rank), and signed package metadata. Loading runs directly on the GPU in ~`54.8` seconds from NVMe with no Python and no runtime compilation. Transformers, vLLM, SGLang, and llama.cpp cannot load this format.

Training, Stage-0 initialization, ablation, and online evaluation compute (`8x NVIDIA H100 80GB SXM5`) was generously donated by **Lambda Inc.** The `L36_widen8` sparse-index right-widening mechanism implements the idea proposed by **Repne Scasb on Discord** of right-widening sparse indexer top-k peaks for multi-token suffix coverage.

Built with DeepSeek AI (`DeepSeek-V4.1-Flash-1214`), NVIDIA NVLabs (`SoloSpec`), NVIDIA Hyperflare (`NVIDIA/hyperflare-inference`), Local Inference Lab (`hyperflare-recipes` and `flashinfer`/`b12x`), Luke Alonso (`lukealonso`), Martin Vit (`voipmonitor`), Fraser Price (SM120 persistent post-attention decode kernel architecture and vocabulary-parallel speculative block sampling), Repne Scasb on Discord (`L36_widen8` right-widening idea), NVIDIA Nemotron open post-training datasets, and compute donated by Lambda Inc. See [Credits](#credits) and [`CREDITS.md`](CREDITS.md).

All 40 target transformer layers, vision tower weights, and Engram embedding tables of `DeepSeek-V4.1-Flash-1214` remain strictly frozen. **LocalSpark v4** upgrades only the speculative proposal path with:
- **Upstream Pre-FFN `GlobalKVTap` (`pre_mtp1_ffn` inside `mtp.1`):** 16-head, `rank=256`, 7-tensor (`13.01 MiB/rank`) read-only cross-attention bridge into target layer 20's frozen compressed global KV cache broadcast across all 4 mHC lanes ahead of `mtp.1.ffn`, `mtp.2.attn`, and `mtp.2.ffn` (zero extra KV VRAM, zero extra TP4 AllReduce), lifting copied-span attention **`12.0x`** over LocalSpark v3.1 (`2.32% -> 27.91%`).
- **Score-Ranked `L36_widen8` Sparse-Index Right-Widening (idea by Repne Scasb on Discord):** Right-widens Layer 36's already-computed top-512 peaks (`[p..p+7]` strictly below `anchor`, capped at `512` slots, zero extra indexer FLOPs, `22.8 us/round` on SM120), holding `91.5%–95.5%` exact distant source-token recall across depths `d=1..7` vs `56.5%–79.7%` for stale `L36_step0`.
- **Stage-0 Data-PCA + 4M-Token NoPE Value Decoder + 98%-TV `dpal_tv_kl` + `1x32` MXFP8 QAT:** Breaks the `Q`-`O` optimization saddle in `245.6 s` (`93.22%` Layer-37 query PCA variance, `76.23%` top-1 NoPE value decoder, `train_Q_cos = 0.8769`), trains with D-PAL survival-weighted `dpal_tv_kl` (`98%` TV + `2%` KL) and `1x32` MXFP8 QAT on the `6` virgin `mtp.{1,2}` shared-FFN weights (`mean_rel_fwd_err = 0.00554`), and pairs with a recalibrated **8-node depth-7 Markov-fused LiteTree head** (`+0.0975` held-out test AL, `n=5,711`) plus SM120 Blackwell kernel fusions.

Verification runs exact multi-rank vocabulary-parallel rejection sampling in Flare, preserving the exact target output distribution at default `temperature=1.0`, `top_p=1.0`. The `gb202` package supports text and images, up to **64 concurrent requests**, **1,048,576 tokens** per request (`22,112,512` KV cache tokens pooled across `4x` 96 GiB cards at `75.84 GiB/GPU` loaded), and serves an OpenAI-compatible API. Full code, sanitized v4 training scripts ([`training/v4/`](https://github.com/brandonmmusic-max/LocalSpark/tree/main/training/v4)), verified JSON datasets, and the model-agnostic `GlobalKVTap` engineering guide ([`docs/GLOBAL_KV_TAP_RECIPE.md`](https://github.com/brandonmmusic-max/LocalSpark/blob/main/docs/GLOBAL_KV_TAP_RECIPE.md)) live at [`github.com/brandonmmusic-max/LocalSpark`](https://github.com/brandonmmusic-max/LocalSpark).

![LocalSpark v4 Architecture](assets/localspark_architecture.png)

## Head-to-Head SM120 Benchmarks: LocalSpark v4 vs v3.1 vs Native DSpark (Hyperflare v0.7.7, `T=1.0`)

Every benchmark below compares **LocalSpark v4** (`gb202-tp4-202612201558`), **LocalSpark v3.1**, and **Native DSpark** on the **exact same Hyperflare v0.7.7 serving binary** and four RTX PRO 6000 Blackwell GPUs (GPUs 0 and 2 Max-Q at 300 W; GPUs 1 and 4 Workstation Edition at 450 W), PCIe `RO=1`, Engram tables in host RAM (`188.8 GiB`), `--mtp-draft-tokens 7 --mtp-adaptive-verification` (`alpha=1.0`), and default sampling (`temperature=1.0`, `top_p=1.0`).

Across all **24 valid decode and held-out cells** (`19` valid decode cells + `5` held-out suites; `0K C=8` excluded due to the `ignore_eos` loop guard noted below):
- **vs Native DSpark (`alpha=1.0`):** **`20 / 24`** valid cells faster (**`17 / 19`** valid decode cells: `4/4` at `0K`, `5/5` at `32K`, `4/5` at `128K`, `4/5` at `256K`; `3/5` held-out), **`23 / 24`** higher measured-window acceptance length (`18/19` decode + `5/5` held-out), and **`21 / 24`** higher depth-1 survival `S_vr(1)` (`16/19` decode + `5/5` held-out).
- **vs LocalSpark v3.1 (`alpha=1.0`):** **`17 / 24`** valid cells faster (`13/19` decode + `4/5` held-out; `19/24` faster vs `v3.1 alpha_opt`) and **`17 / 24`** higher measured-window AL (`12/19` decode + `5/5` held-out).

### 1. Sustained Decode Scaling (`0K` & `32K`, `llm-inference-bench v0.9.2`, `T=1.0`)

![Sustained Decode Scaling 0K and 32K](assets/throughput_scaling.png)

| Context | Conc | Native DSpark | LocalSpark v3.1 | **LocalSpark v4** | v4 vs Native | v4 vs v3.1 | Measured AL (`v4` / `v3.1` / `ND`) | Depth-1 `S_vr(1)` (`v4` / `ND`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `0K` | `C=1` | `439.2` | `450.0` | **`447.8`** | **`+8.7` (`+1.97%`)** | `-2.2` (`-0.50%`) | **`2.540`** / `2.428` / `2.282` | **`71.3%`** / `70.5%` |
| `0K` | `C=4` | `978.5` | `973.2` | **`1,000.6`** | **`+22.1` (`+2.26%`)** | **`+27.4` (`+2.82%`)** | **`2.387`** / `2.311` / `2.308` | `68.2%` / `68.2%` |
| `0K` | `C=8`* | `1,305.3` | `1,339.4` | `N/A`* | `N/A`* | `N/A`* | `N/A`* (`prom 2.209`) / `2.063` / `1.827` | `65.5%` / `55.6%` |
| `0K` | `C=16` | `1,829.0` | `1,875.3` | **`1,878.6`** | **`+49.6` (`+2.71%`)** | **`+3.3` (`+0.18%`)** | **`2.000`** / `1.944` / `1.815` | **`60.8%`** / `55.0%` |
| `0K` | `C=64` | `3,528.9` | `3,517.3` | **`3,578.0`** | **`+49.1` (`+1.39%`)** | **`+60.7` (`+1.73%`)** | `1.826` / `1.826` / `1.797` | **`56.9%`** / `56.3%` |
| `32K` | `C=1` | `437.9` | `449.0` | **`441.8`** | **`+3.9` (`+0.90%`)** | `-7.3` (`-1.62%`) | `2.396` / `2.402` / `2.285` | **`71.6%`** / `70.7%` |
| `32K` | `C=4` | `962.6` | `985.8` | **`967.9`** | **`+5.3` (`+0.55%`)** | `-17.9` (`-1.82%`) | `2.302` / `2.317` / `2.246` | `66.7%` / `66.8%` |
| `32K` | `C=8` | `1,294.2` | `1,305.1` | **`1,346.7`** | **`+52.4` (`+4.05%`)** | **`+41.6` (`+3.19%`)** | **`2.247`** / `2.031` / `1.963` | **`67.3%`** / `61.1%` |
| `32K` | `C=16` | `1,853.4` | `1,848.8` | **`1,884.1`** | **`+30.7` (`+1.66%`)** | **`+35.3` (`+1.91%`)** | `1.988` / `2.033` / `1.966` | **`62.9%`** / `60.4%` |
| `32K` | `C=64` | `3,466.7` | `3,460.9` | **`3,509.7`** | **`+43.0` (`+1.24%`)** | **`+48.8` (`+1.41%`)** | `1.834` / `1.841` / `1.814` | **`59.5%`** / `57.9%` |

*\*`0K C=8` on LocalSpark v4 triggered the `llm-inference-bench` `ignore_eos=True` exact-repetition loop guard on 1 of 8 open-ended streams (`aggregate_tps = -3.0`, excluded from the `19` valid decode cells; Prometheus warmup+window AL was `2.209`). All `19` valid decode cells and all `5` held-out suites had `0` errors and `0` loops.*

### 2. Ultra-Long-Context Decode (`128K` & `256K`) and Cold Prefill (`8K` to `128K`)

![Long-Context 128K and 256K Scaling and Cold Prefill](assets/long_context_scaling.png)

| Context | Conc | Native DSpark | LocalSpark v3.1 | **LocalSpark v4** | v4 vs Native | v4 vs v3.1 | Measured AL (`v4` / `v3.1` / `ND`) | Graph Latency (`v4` vs `ND`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `128K` | `C=1` | `439.5` | `437.9` | **`442.7`** | **`+3.3` (`+0.74%`)** | **`+4.8` (`+1.10%`)** | **`2.417`** / `2.378` / `2.350` | `5.45` vs `5.34 ms` |
| `128K` | `C=4` | `959.6` | `947.4` | `955.0` | `-4.7` (`-0.48%`) | **`+7.6` (`+0.80%`)** | **`2.214`** / `2.167` / `2.189` | `9.27` vs `9.12 ms` |
| `128K` | `C=8` | `1,299.0` | `1,333.1` | **`1,302.7`** | **`+3.7` (`+0.29%`)** | `-30.4` (`-2.28%`) | `2.070` / `2.081` / `2.024` | `12.67` vs `12.42 ms` |
| `128K` | `C=16` | `1,828.8` | `1,831.6` | **`1,848.8`** | **`+19.9` (`+1.09%`)** | **`+17.2` (`+0.94%`)** | **`2.094`** / `1.863` / `1.986` | `18.10` vs `17.38 ms` |
| `128K` | `C=32` | `2,460.0` | `2,435.0` | **`2,482.1`** | **`+22.1` (`+0.90%`)** | **`+47.1` (`+1.93%`)** | `1.910` / `2.063` / `1.850` | `24.64` vs `24.07 ms` |
| `256K` | `C=1` | `440.3` | `431.0` | **`453.3`** | **`+13.0` (`+2.96%`)** | **`+22.3` (`+5.18%`)** | **`2.517`** / `2.329` / `2.381` | `5.54` vs `5.40 ms` |
| `256K` | `C=4` | `928.0` | `935.4` | `922.7` | `-5.3` (`-0.57%`) | `-12.7` (`-1.36%`) | **`2.210`** / `2.173` / `2.186` | `9.58` vs `9.41 ms` |
| `256K` | `C=8` | `1,287.3` | `1,304.3` | **`1,298.4`** | **`+11.0` (`+0.86%`)** | `-5.9` (`-0.45%`) | **`2.174`** / `2.064` / `2.118` | `13.33` vs `13.12 ms` |
| `256K` | `C=16` | `1,776.8` | `1,795.8` | **`1,807.3`** | **`+30.6` (`+1.72%`)** | **`+11.5` (`+0.64%`)** | **`2.068`** / `2.051` / `1.880` | `18.31` vs `16.87 ms` |
| `256K` | `C=32` | `2,389.6` | `2,404.3` | **`2,426.0`** | **`+36.5` (`+1.53%`)** | **`+21.7` (`+0.90%`)** | `1.915` / `1.836` / `1.997` | **`25.26`** vs `26.73 ms` |

Cold prefill saturates SM120 compute within `-1.50%` to `+0.21%` of Native DSpark: **`47,527`** vs `47,428 tok/s` at `8K` (`0.172s` TTFT), `59,912` vs `60,823` at `32K` (`0.547s`), `62,131` vs `62,569` at `64K` (`1.055s`), and `62,868` client / `63,442` GPU vs `63,104` / `63,702` at `128K` (`2.085s`).

### 3. Held-Out Multi-Domain Evaluations (`eval_60` & `eval_210`, `T=1.0`, `0` Errors, `0` Loops)

![Held-Out eval_60 and eval_210 Comparison](assets/heldout_eval_comparison.png)

| Suite (6 Stratified Domains) | Native DSpark | LocalSpark v3.1 | **LocalSpark v4** | v4 vs Native | v4 vs v3.1 | Accept Length (`v4` / `v3.1` / `ND`) | Depth-1 `S_vr(1)` (`v4` / `ND`) |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `eval_60 C=1` Cold (`60/60`) | `474.6` | `475.7` | **`482.5`** | **`+7.9` (`+1.66%`)** | **`+6.8` (`+1.43%`)** | **`2.902`** / `2.820` / `2.790` | **`77.6%`** / `74.7%` |
| `eval_60 C=1` Warm (`60/60`) | `501.2` | `484.2` | `487.3` | `-13.9` (`-2.77%`) | **`+3.1` (`+0.64%`)** | **`2.824`** / `2.778` / `2.809` | **`77.0%`** / `74.3%` |
| `eval_60 C=60` (`60/60`) | `2,261.7` | `2,318.4` | **`2,334.8`** | **`+73.1` (`+3.23%`)** | **`+16.4` (`+0.71%`)** | **`2.656`** / `2.553` / `2.522` | **`71.0%`** / `68.2%` |
| `eval_210 C=16` (`210/210`) | `1,531.7` | `1,555.2` | **`1,560.1`** | **`+28.4` (`+1.85%`)** | **`+4.9` (`+0.32%`)** | **`2.597`** / `2.576` / `2.553` | **`70.7%`** / `69.1%` |
| `eval_210 C=60` (`210/210`) | `2,673.6` | `2,691.7` | `2,672.2` | `-1.4` (`-0.05%`) | `-19.5` (`-0.72%`) | **`2.648`** / `2.594` / `2.570` | **`70.9%`** / `69.4%` |

### 4. SM120 Quality Verification Scope (`T=1.0`)

![SM120 Lossless Quality and Verification Scope](assets/production_qualification.png)

Verified live on LocalSpark v4 (`gb202-tp4-202612201558`, Hyperflare `v0.7.7`, `0` server errors, `0` inference errors, `0` reasoning truncations):
- **Back-to-back reasoning profiles (`C=30`, `T=1.0`):** `90/90` perfect: LAVD `30/30 EXACT` (`133.3` agg / `132.8` req tok/s, `9,661` avg tok), Estonia `30/30 PASS` (`109.0` agg / `108.3` req tok/s, `7.0s` avg), Hotel Lights `30/30 EXACT` (`96.7` agg / `96.6` req tok/s, `7,530` avg tok).
- **Multimodal vision & OCR (`C=1` & `C=4`):** `10/13 PASS` (`10/10` non-console images, `0` server errors; `3` misses occurred exclusively on the tiny Nebius console screenshot: 1 transposed character pair `wv`/`vw`, 1 `l`/`1` glyph substitution, and 1 reasoning `2048`-token cap).
- **Agentic `C=30` & BFCL v4 `C=60`:** Not run on LocalSpark v4. On prior release **LocalSpark v3.1** (`gb202` commit `2560824a819d728257d1c305cafddc03bb3accbc`), those suites passed with `240/240 PASS` Agentic `C=30` (`49.9s`, `0` failures) and `82.59%` BFCL v4 `C=60` (`7/7` vs Stock `81.59%`, `0` errors).

### 5. SM120 Per-Graph Latency Parity & H100 Ablation Ladder

![SM120 Per-Graph Latency Parity](assets/latency_engineering.png)

![LocalSpark v4 H100 Ablation Ladder, Placement Lab and LiteTree Recalibration](assets/training_dynamics.png)

On Lambda Inc. `8x H100 SXM5` exact `T=1.0` full-`129,280`-vocab evaluation:
- **380-anchor `scry_probe` (`10` sequences):** `LocalSpark v4` merged achieves `AL_d8 = 5.1154` (`+0.1823` over `v31_notap = 4.9331`, `8/10` sequences won, exact `2^10` paired permutation one-sided `p = 0.0039` / two-sided `p = 0.0078`; `+0.3489` over untouched Stock 1214 `4.7665`), with Subset B long-copy lifting to `6.9083` (`+0.2664`, `b1 = 7.6072` `+0.4638`, `sp17 = 27.91%`, `12.0x` v3.1).
- **Online `eval_long_copy_16` (`16` unseen `18K–41K` prompts):** LocalSpark v4 wins `4/4` tree widths vs v3.1 (`V4: 3.2301` vs `3.2198`, `V8: 4.6873` vs `4.5799`, `V16: 5.1397` vs `5.0606`, `dyn_V*: 4.1740` vs `3.8492` `+0.3248`).

## Prior Releases

- **LocalSpark v3.1 (`gb202` commit `2560824a819d728257d1c305cafddc03bb3accbc`):** `post_mtp2` `GlobalKVTap`, `L36_step0` indices, `1,500`-step FP8 `32x32` LoRA MTP, 8-node depth-7 LiteTree; `16/25` cells faster vs Native DSpark, `90/90` reasoning, `240/240` Agentic `C=30`, `82.59%` BFCL v4 `C=60`, `12/13` Vision (`8/8` `C=4`).
- **LocalSpark v1 (December 15, 2026):** Archived in [`github.com/brandonmmusic-max/LocalSpark/tree/main/v1`](https://github.com/brandonmmusic-max/LocalSpark/tree/main/v1).

See the `gb202` hardware revision `README.md` for download, verification, and launch instructions.

## Credits

- **Compute donation:** **Lambda Inc.** ([`lambda.ai`](https://lambda.ai)) generously donated the **8x NVIDIA H100 80GB SXM5** GPU compute used for corpus feature capture, Stage-0 warm-start initialization, Stage-1A/1B online distillation and ablations, `GlobalKVTap` training, Markov-coupled LiteTree recalibration, and online `T=1.0` evaluation.
- **Right-widening index idea:** **Repne Scasb on Discord** proposed right-widening sparse indexer top-k peaks to cover multi-token speculative continuations (implemented and validated in LocalSpark v4 as score-ranked `L36_widen8`, lifting exact distant source-token recall across depths `d=1..7` from `56.5%–79.7%` to `91.5%–95.5%` with zero extra indexer FLOPs).
- **Base model:** DeepSeek-V4.1-Flash-1214 by DeepSeek AI ([`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214), MIT License). All 40 target transformer layers, Sparse-MLA weights, routed and shared MoE experts, vision tower, Engram embedding tables, tokenizer, chat template, and initial MTP and Markov heads originate from this release. Target backbone weights remain strictly frozen in LocalSpark.
- **SoloSpec foundation:** NVIDIA NVLabs SoloSpec ([`NVlabs/SoloSpec`](https://github.com/NVlabs/SoloSpec), MIT License, Hao Guo and collaborators, referenced at commit `054ba23889a14c2757ccd1f12d75d0833759fdb0`). LocalSpark builds on SoloSpec's expected-length speculative training objective and LiteTree branching verification concept, adapting and extending them from dense LoRA self-speculation into a dedicated Multi-Token Prediction (MTP) + `GlobalKVTap` + Markov-coupled tree speculator for sparse MoE models.
- **Serving runtime:** Hyperflare (Flare) `v0.7.7`, [`NVIDIA/hyperflare-inference`](https://github.com/NVIDIA/hyperflare-inference) (Apache-2.0, base commit `e6ec8ebc`), developed by NVIDIA Hyperflare contributors together with Luke Alonso, Martin Vit (`voipmonitor`), Jason Cook, and community contributors. Exact packed verification graph selection, adaptive prefix scoring, occupancy-guarded speculative cost modeling, and multi-rank vocabulary-parallel rejection sampling are provided by Flare.
- **Model recipes, lossless CSF encoding, and release layout:** Local Inference Lab ([`local-inference-lab/hyperflare-recipes`](https://github.com/local-inference-lab/hyperflare-recipes), Apache-2.0, base commit `62f71150`; lossless CSF MXFP4 block-scale encoding `row-base-offset1-u24-exceptions/1`; `llm-inference-bench v0.9.2`; and the multi-branch Flare Hugging Face release layout established in [`local-inference-lab/DeepSeek-V4.1-Flash-1017-FLARE`](https://huggingface.co/local-inference-lab/DeepSeek-V4.1-Flash-1017-FLARE)).
- **SM120 kernels and PCIe TP4 collectives:** `b12x` and FlashInfer by Luke Alonso (`lukealonso`) and Local Inference Lab ([`local-inference-lab/flashinfer`](https://github.com/local-inference-lab/flashinfer), Apache-2.0, base commit `b0e67f2f8`), with Martin Vit (`voipmonitor`) for split-lagged mHC overlapped with PCIe AllReduce, compact prequantized W4A8 MoE kernels, fused RoPE registration, BF16 TC-GEMV split-K and `DualBf16TCGemv` kernels, full-row Markov shortlists, and SM120 PCIe TP4 `RO=1` collective optimizations.
- **Persistent decode megakernel architecture and vocabulary-parallel block-rejection equations:** Fraser Price ([SM120 DeepSeek-V4.1 persistent decoder and vocabulary-parallel sampler](https://huggingface.co/fraserprice/DeepSeek-4.1-Flash-1017-BRRR), Apache-2.0, published October 25, 2026, revision `e23ec13ccbe2`). The SM120 persistent post-attention decode megakernel architecture (`J_WOA` through `J_XF`, 40x128 chunk-pipelined PCIe AllReduce overlap, mHC/Sinkhorn-20 stages, and lock-free route-table coalescing in `src/brrr/kernels/decoder.cu`) was rewritten in CuTe DSL and extended in `b12x` (`local-inference-lab/flashinfer`), and the compact per-rank vocabulary summaries and speculative block-acceptance equations (`src/brrr/vp_sampling.py`) were adapted and extended for Flare's FP32 contract in `local-inference-lab/hyperflare-recipes` (`vocabulary_sampling.py`); both are compiled into the `gb202` package.
- **Training prompt sources:** NVIDIA Nemotron open post-training and cascade prompt collections: [`nvidia/Nemotron-Post-Training-Dataset-v2`](https://huggingface.co/datasets/nvidia/Nemotron-Post-Training-Dataset-v2) (`math`, `code`, `chat`, `stem` splits), [`nvidia/Nemotron-Cascade-2-SFT-Data`](https://huggingface.co/datasets/nvidia/Nemotron-Cascade-2-SFT-Data), and [`nvidia/Nemotron-Cascade-2-RL-data`](https://huggingface.co/datasets/nvidia/Nemotron-Cascade-2-RL-data), subject to each dataset's upstream NVIDIA Open Data / CC-BY license terms. Online target completions were generated directly by DeepSeek-V4.1-Flash-1214.
- **LocalSpark architecture, online distillation recipe, SM120 latency engineering, evaluation, and packaging:** Brandon M. Music (Local Inference Lab). Original contributions include the `GlobalKVTap` zero-VRAM, zero-AllReduce read-only 16-head (`rank=256`) cross-attention bridge into target layer 20's frozen compressed global KV cache; controlled placement ablation proving pre-FFN injection (`pre_mtp1_ffn` / `pre_mtp2_ffn` broadcast across 4 mHC lanes ahead of downstream MoE denoising) outperforms post-FFN placement; Stage-0 Layer-37 copy-head DATA-PCA + 4M-token NoPE Layer-20 value-decoder + FP64 ridge warm-start initialization; score-ranked `L36_widen8` sparse-index right-widening implementation (`22.8 us/round` on SM120, building on Repne Scasb's right-widening idea); 98%-TV + 2%-KL `dpal_tv_kl` D-PAL survival-weighted expected-AL distillation with `1x32` MXFP8 QAT on virgin `mtp.{1,2}` shared-FFN weights; Markov-fused 8-node depth-7 LiteTree recalibration; SM120 latency fusions (expanded fused `GlobalKVTap` up to `M<=64`, 2-kernel 1-AllGather vocabulary-parallel tree verifier, fused LiteTree prologue and unpack/confidence epilogue, batched 6-layer tree KV commit, `TILE=128` full-row Markov shortlist, SM120 decode Triton PDL, `FusedRouterTopK` DSMEM cluster split-K with PDL); TP-consensus `b12x` autotune persistence fixing mixed-SKU cache poisoning; Helios execution-occupancy cost guarding; and end-to-end head-to-head evaluation on 4x RTX PRO 6000 Blackwell TP4.
