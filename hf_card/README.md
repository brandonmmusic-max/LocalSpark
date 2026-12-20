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
- moe
- tensor-parallel
- gb202
- conversational
- vision
---

# DeepSeek-V4.1-Flash-1214 LocalSpark for Flare

This repository publishes a prepared **Hyperflare (Flare) v0.7.7** runtime package for **DeepSeek-V4.1-Flash-1214** equipped with the **LocalSpark** lossless speculative decoder, built for four-GPU tensor-parallel serving on NVIDIA RTX PRO 6000 Blackwell (`gb202`, SM120) GPUs. Flare is a native Rust inference runtime (`NVIDIA/hyperflare-inference`). Each hardware revision contains prepared weights, compiled SM120 CUDA kernels, captured execution graphs (`137` graphs/rank, including `73` SM120 same-stream decode Triton PDL graphs), and signed package metadata. Loading runs directly on the GPU in ~58.5 seconds with no Python and no runtime compilation. Transformers, vLLM, SGLang, and llama.cpp cannot load this format.

Training and distillation compute for this release was generously donated by **Lambda Labs** (`8x NVIDIA H100 80GB SXM5`).

Built with DeepSeek AI (`DeepSeek-V4.1-Flash-1214`), NVIDIA NVLabs (`SoloSpec`), NVIDIA Hyperflare (`NVIDIA/hyperflare-inference`), Local Inference Lab (`hyperflare-recipes` and `flashinfer`/`b12x`), Luke Alonso (`lukealonso`), Martin Vit (`voipmonitor`), NVIDIA Nemotron open post-training datasets, and compute donated by Lambda Labs. See [Credits](#credits) and [`CREDITS.md`](CREDITS.md).

All 40 target transformer layers, vision tower weights, and Engram embedding tables of `DeepSeek-V4.1-Flash-1214` remain strictly frozen. LocalSpark replaces only the speculative proposal side with a **GlobalKVTap read-only global KV cross-attention bridge** (16 heads, `rank=256` inside `mtp.2`, attending into target layer 20's frozen compressed global KV cache via layer 36's already-computed top-512 sparse DSA indices with zero extra KV VRAM and zero extra TP4 AllReduce), a **1,500-step dual short- and long-context distilled MTP backbone**, an **8-node depth-7 Markov-fused LiteTree head**, and **SM120 Blackwell latency-parity kernel fusions** (expanded fused GlobalKVTap up to `M<=64`, 2-kernel 1-AllGather vocabulary-parallel tree verifier, `TILE=128` full-row Markov shortlist, `DualBf16TCGemv`, fused LiteTree prologue/epilogue, batched 6-layer tree KV commit, and TP-consensus `b12x` autotuning). Verification runs exact multi-rank vocabulary-parallel rejection sampling in Flare, preserving the exact target output distribution at default `temperature=1.0`, `top_p=1.0`.

The signed `gb202` package supports text and images, up to **64 concurrent requests**, **1,048,576 tokens** per request (`22,174,208` KV cache tokens pooled across 4x 96 GiB cards at `75.27 GiB/GPU` loaded), and serves an OpenAI-compatible API. Full code, training logs, kernel details, archived December 15, 2026 (`v1`) benchmarks, and a model-agnostic guide for adding `GlobalKVTap` to other transformers whose MTP heads cannot access global KV caches ([`docs/GLOBAL_KV_TAP_RECIPE.md`](https://github.com/brandonmmusic-max/LocalSpark/blob/main/docs/GLOBAL_KV_TAP_RECIPE.md) and [`training/global_kv_tap_reference.py`](https://github.com/brandonmmusic-max/LocalSpark/blob/main/training/global_kv_tap_reference.py)) live at [`github.com/brandonmmusic-max/LocalSpark`](https://github.com/brandonmmusic-max/LocalSpark).

![LocalSpark Architecture](assets/localspark_architecture.png)

## Head-to-Head Benchmarks vs Native DSpark (Identical Hyperflare v0.7.7 Stack, `T=1.0`)

Every benchmark below compares **LocalSpark** against **Native DSpark** exported and served on the **exact same Hyperflare v0.7.7 stack** (`NVIDIA/hyperflare-inference` `e6ec8ebc` + occupancy-guarded cost model, `flashinfer`/`b12x` `b0e67f2f8` + TP-consensus autotuning, `hyperflare-recipes` `62f71150`), on the exact same four RTX PRO 6000 Blackwell GPUs (GPUs 0 and 2 Max-Q at 300 W; GPUs 1 and 4 Workstation Edition at 450 W), PCIe `RO=1`, Engram tables in host RAM (~189 GiB), seven MTP draft tokens per round with default `--mtp-adaptive-verification` (`alpha=1.0`), and default sampling (`temperature=1.0`, `top_p=1.0`). Zero repetition loops and zero server errors occurred across all runs.

Across all **25 decode and held-out cells** (`0K`, `32K`, `128K`, `256K`, `eval_60`, and `eval_210`), LocalSpark wins **16/25 cells in throughput**, **17/25 in acceptance length (`AL`)**, **18/25 in depth-1 survival `S_vr(1)`**, **5/5 in held-out raw draft acceptance rate**, **4/5 at `256K` context**, and **3/4 in cold prefill (`8K` to `128K`)**.

### 1. Sustained Decode Scaling (`0K` & `32K`, `llm-inference-bench v0.9.2`, `T=1.0`)

![Sustained Decode Scaling 0K and 32K](assets/throughput_scaling.png)

| Context | Concurrency | Native DSpark (`v0.7.7`) | LocalSpark (`v0.7.7`) | Throughput Delta | Accept Length (`LS` vs `ND`) | Depth-1 `S_vr(1)` |
| --- | --- | --- | --- | --- | --- | --- |
| `0K` | `C=1` | `439.2 tok/s` | **`450.0 tok/s`** | **`+10.9` (`+2.48%`)** | **`2.429`** vs `2.283` | **`71.6%`** vs `70.5%` |
| `0K` | `C=4` | `978.5 tok/s` | `973.2 tok/s` | `-5.3` (`-0.54%`) | `2.376` vs `2.383` | `67.2%` vs `68.2%` |
| `0K` | `C=8` | `1,305.3 tok/s` | **`1,339.4 tok/s`** | **`+34.1` (`+2.62%`)** | **`2.297`** vs `2.242` | **`62.2%`** vs `55.6%` |
| `0K` | `C=16` | `1,829.0 tok/s` | **`1,875.3 tok/s`** | **`+46.3` (`+2.53%`)** | **`2.221`** vs `2.214` | **`60.1%`** vs `55.0%` |
| `0K` | `C=64` | `3,528.9 tok/s` | `3,517.3 tok/s` | `-11.6` (`-0.33%`) | **`2.166`** vs `2.149` | **`59.2%`** vs `56.3%` |
| `32K` | `C=1` | `437.9 tok/s` | **`449.0 tok/s`** | **`+11.2` (`+2.55%`)** | **`2.403`** vs `2.285` | **`71.5%`** vs `70.7%` |
| `32K` | `C=4` | `962.6 tok/s` | **`985.8 tok/s`** | **`+23.2` (`+2.41%`)** | **`2.395`** vs `2.319` | **`67.7%`** vs `66.8%` |
| `32K` | `C=8` | `1,294.2 tok/s` | **`1,305.1 tok/s`** | **`+10.8` (`+0.84%`)** | **`2.276`** vs `2.221` | **`63.0%`** vs `61.2%` |
| `32K` | `C=16` | `1,853.4 tok/s` | `1,848.8 tok/s` | `-4.6` (`-0.25%`) | `2.210` vs `2.214` | **`63.9%`** vs `60.4%` |
| `32K` | `C=64` | `3,466.7 tok/s` | `3,460.9 tok/s` | `-5.8` (`-0.17%`) | **`2.165`** vs `2.148` | **`59.5%`** vs `57.9%` |

### 2. Long-Context Decode (`128K` & `256K`) and Cold Prefill (`8K` to `128K`)

![Long-Context 128K and 256K Scaling and Cold Prefill](assets/long_context_scaling.png)

| Context | Concurrency | Native DSpark (`v0.7.7`) | LocalSpark (`v0.7.7`) | Throughput Delta | Graph Latency (`LS` vs `ND`) | Accept Length (`LS` vs `ND`) |
| --- | --- | --- | --- | --- | --- | --- |
| `128K` | `C=1` | `439.5 tok/s` | `437.9 tok/s` | `-1.5` (`-0.35%`) | `5.422` vs `5.339 ms` | **`2.379`** vs `2.350` |
| `128K` | `C=4` | `959.6 tok/s` | `947.4 tok/s` | `-12.2` (`-1.27%`) | `9.147` vs `9.119 ms` | `2.260` vs `2.324` |
| `128K` | `C=8` | `1,299.0 tok/s` | **`1,333.1 tok/s`** | **`+34.1` (`+2.63%`)** | `12.452` vs `12.420 ms` | **`2.253`** vs `2.240` |
| `128K` | `C=16` | `1,828.8 tok/s` | **`1,831.6 tok/s`** | **`+2.8` (`+0.15%`)** | **`16.273`** vs `17.376 ms` | `2.134` vs `2.201` |
| `128K` | `C=32` | `2,460.0 tok/s` | `2,435.0 tok/s` | `-25.0` (`-1.02%`) | `27.062` vs `24.068 ms` | **`2.202`** vs `2.172` |
| `256K` | `C=1` | `440.3 tok/s` | `431.0 tok/s` | `-9.3` (`-2.10%`) | **`5.394`** vs `5.398 ms` | `2.330` vs `2.382` |
| `256K` | `C=4` | `928.0 tok/s` | **`935.4 tok/s`** | **`+7.4` (`+0.80%`)** | **`9.277`** vs `9.413 ms` | **`2.280`** vs `2.274` |
| `256K` | `C=8` | `1,287.3 tok/s` | **`1,304.3 tok/s`** | **`+16.9` (`+1.32%`)** | **`12.648`** vs `13.123 ms` | `2.234` vs `2.287` |
| `256K` | `C=16` | `1,776.8 tok/s` | **`1,795.8 tok/s`** | **`+19.0` (`+1.07%`)** | `18.261` vs `16.866 ms` | **`2.213`** vs `2.154` |
| `256K` | `C=32` | `2,389.6 tok/s` | **`2,404.3 tok/s`** | **`+14.8` (`+0.62%`)** | **`24.433`** vs `26.733 ms` | `2.167` vs `2.193` |

Cold prefill matches full SM120 compute saturation with zero draft overhead, winning 3 of 4 context lengths: `47,324` vs `47,428 tok/s` at `8K` (`0.173s` TTFT on both), **`60,937`** vs `60,823 tok/s` at `32K` (`0.538s`), **`62,760`** vs `62,569 tok/s` at `64K` (`1.044s`), and **`63,125`** vs `63,104 tok/s` at `128K` (`2.076s`, `63,720 tok/s` GPU prefill).

### 3. Held-Out Multi-Domain Evaluations (`eval_60` & `eval_210`, `T=1.0`)

![Held-Out eval_60 and eval_210 Comparison](assets/heldout_eval_comparison.png)

| Suite (6 Stratified Domains) | Native DSpark (`v0.7.7`) | LocalSpark (`v0.7.7`, `a=1.0`) | Throughput Delta | Raw Draft Acc (`LS` vs `ND`) | Depth-1 `S_vr(1)` |
| --- | --- | --- | --- | --- | --- |
| `eval_60 C=1` Cold (`60/60 ok`) | `474.6 tok/s` | **`475.7 tok/s`** | **`+1.1` (`+0.23%`)** | **`58.8%`** vs `51.5%` (`+7.3 pp`) | **`77.9%`** vs `74.7%` |
| `eval_60 C=1` Warm (`60/60 ok`) | `501.2 tok/s` | `484.2 tok/s` | `-17.0` (`-3.39%`) | **`59.4%`** vs `51.6%` (`+7.8 pp`) | **`77.8%`** vs `74.3%` |
| `eval_60 C=60` (`60/60 ok`) | `2,261.7 tok/s` | **`2,318.4 tok/s`** | **`+56.7` (`+2.51%`)** | **`70.1%`** vs `69.0%` (`+1.1 pp`) | **`69.6%`** vs `68.2%` |
| `eval_210 C=16` (`210/210 ok`) | `1,531.7 tok/s` | **`1,555.2 tok/s`** | **`+23.5` (`+1.53%`)** | **`71.0%`** vs `69.3%` (`+1.7 pp`) | **`70.4%`** vs `69.1%` |
| `eval_210 C=60` (`210/210 ok`) | `2,673.6 tok/s` | **`2,691.7 tok/s`** | **`+18.1` (`+0.68%`)** | **`70.8%`** vs `70.0%` (`+0.8 pp`) | **`70.3%`** vs `69.4%` |

### 4. Lossless Quality, Tool-Calling & Multimodal Production Qualification (`T=1.0`)

![Live Production Qualification on Hyperflare v0.7.7](assets/production_qualification.png)

Verified live against the signed `gb202` package on Hyperflare v0.7.7 (`0` server errors, `0` inference errors, `0` truncations):

- **Back-to-back reasoning profiles (`C=30`, `T=1.0`):** `90/90` perfect — LAVD `30/30 EXACT` (`132.3 tok/s` mean req gen), Estonia `30/30 PASS` (`111.7 tok/s`), Hotel Lights `30/30 EXACT` (`100.6 tok/s`).
- **Agentic tool-call & multi-turn suite (`C=30`):** `240/240 PASS` in `49.9s` (`30/30` tool calls across all tool round-trip, error-recovery, custom free-text, and parallel tool cases; `30/30` on streamed DeepSeek-V4.1 edge cases).
- **BFCL v4 7-category suite at full concurrency (`C=60`, `T=1.0`):** **`82.59%` mean** (`0` inference errors, `414s` wall) vs Stock 1214's `81.59%` (`+1.00 pp`, beating Stock on `7/7` categories: `simple_python` `92.75%`, `multiple` `92.00%`, `parallel` `90.50%`, `parallel_multiple` `82.50%`, `live_simple` `80.23%`, `multi_turn_base` `71.00%`, `irrelevance` `69.17%`).
- **Multimodal vision & OCR (`C=1` & `C=4`):** `8/8 PASS` concurrent `C=4` batch in `2.68s` (`12/13` overall, `0` server errors).

### 5. SM120 Per-Graph Latency Parity & Lambda Labs 8x H100 Distillation

![SM120 Per-Graph Latency Parity](assets/latency_engineering.png)

![Online Distillation and LiteTree Training Dynamics on Lambda Labs 8x H100](assets/training_dynamics.png)

See the `gb202` hardware revision `README.md` for download, verification, and launch instructions.

## Credits

- **Compute donation:** **Lambda Labs** ([`lambda.ai`](https://lambda.ai)) generously donated the **8x NVIDIA H100 80GB SXM5** GPU compute used for online distillation, MTP + GlobalKVTap training, and Markov-coupled LiteTree optimization for this release.
- **Base model:** DeepSeek-V4.1-Flash-1214 by DeepSeek AI ([`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214), MIT License). All 40 target transformer layers, Sparse-MLA weights, routed and shared MoE experts, vision tower, Engram embedding tables, tokenizer, chat template, and initial MTP and Markov heads originate from this release. Target backbone weights remain strictly frozen in LocalSpark.
- **SoloSpec foundation:** NVIDIA NVLabs SoloSpec ([`NVlabs/SoloSpec`](https://github.com/NVlabs/SoloSpec), MIT License, Hao Guo and collaborators, referenced at commit `054ba23889a14c2757ccd1f12d75d0833759fdb0`). LocalSpark builds on SoloSpec's expected-length speculative training objective and LiteTree branching verification concept, adapting and extending them from dense LoRA self-speculation into a dedicated Multi-Token Prediction (MTP) + GlobalKVTap + Markov-coupled tree speculator for sparse MoE models.
- **Serving runtime:** Hyperflare (Flare) `v0.7.7`, [`NVIDIA/hyperflare-inference`](https://github.com/NVIDIA/hyperflare-inference) (Apache-2.0, base commit `e6ec8ebc`), developed by NVIDIA Hyperflare contributors together with Luke Alonso, Martin Vit (`voipmonitor`), Jason Cook, and community contributors. Exact packed verification graph selection, adaptive prefix scoring, occupancy-guarded speculative cost modeling, and multi-rank vocabulary-parallel rejection sampling are provided by Flare.
- **Model recipes, lossless CSF encoding, and release layout:** Local Inference Lab ([`local-inference-lab/hyperflare-recipes`](https://github.com/local-inference-lab/hyperflare-recipes), Apache-2.0, base commit `62f71150`; lossless CSF MXFP4 block-scale encoding `row-base-offset1-u24-exceptions/1`; `llm-inference-bench v0.9.2`; and the multi-branch Flare Hugging Face release layout established in [`local-inference-lab/DeepSeek-V4.1-Flash-1017-FLARE`](https://huggingface.co/local-inference-lab/DeepSeek-V4.1-Flash-1017-FLARE)).
- **SM120 kernels and PCIe TP4 collectives:** `b12x` and FlashInfer by Luke Alonso (`lukealonso`) and Local Inference Lab ([`local-inference-lab/flashinfer`](https://github.com/local-inference-lab/flashinfer), Apache-2.0, base commit `b0e67f2f8`), with Martin Vit (`voipmonitor`) for split-lagged mHC overlapped with PCIe AllReduce, compact prequantized W4A8 MoE kernels, fused RoPE registration, BF16 TC-GEMV split-K and `DualBf16TCGemv` kernels, full-row Markov shortlists, and SM120 PCIe TP4 `RO=1` collective optimizations.
- **Training prompt sources:** NVIDIA Nemotron open post-training and cascade prompt collections: [`nvidia/Nemotron-Post-Training-Dataset-v2`](https://huggingface.co/datasets/nvidia/Nemotron-Post-Training-Dataset-v2) (`math`, `code`, `chat`, `stem` splits), [`nvidia/Nemotron-Cascade-2-SFT-Data`](https://huggingface.co/datasets/nvidia/Nemotron-Cascade-2-SFT-Data), and [`nvidia/Nemotron-Cascade-2-RL-data`](https://huggingface.co/datasets/nvidia/Nemotron-Cascade-2-RL-data), subject to each dataset's upstream NVIDIA Open Data / CC-BY license terms. Online target completions were generated directly by DeepSeek-V4.1-Flash-1214.
- **LocalSpark architecture, online distillation recipe, SM120 latency engineering, evaluation, and packaging:** Brandon M. Music (Local Inference Lab). Original contributions include the GlobalKVTap zero-VRAM, zero-AllReduce read-only 16-head (`rank=256`) cross-attention bridge inside `mtp.2` into target layer 20's frozen compressed global KV cache via layer 36's top-512 sparse DSA indices, dual short- and long-context online distillation (`1,500` cached FP8 steps on 8x H100 SXM5) with an 8-node depth-7 Markov-fused LiteTree head (SWA + EMA), SM120 latency fusions (expanded fused GlobalKVTap up to `M<=64`, 2-kernel 1-AllGather vocabulary-parallel tree verifier, fused LiteTree prologue and unpack/confidence epilogue, batched 6-layer tree KV commit, `TILE=128` full-row Markov shortlist, SM120 decode Triton PDL, `FusedRouterTopK` DSMEM cluster split-K with PDL), TP-consensus `b12x` autotune persistence fixing mixed-SKU cache poisoning, Helios execution-occupancy cost guarding, and end-to-end head-to-head evaluation on 4x RTX PRO 6000 Blackwell TP4.
