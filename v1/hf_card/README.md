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

Built on the work of DeepSeek AI (`DeepSeek-V4.1-Flash-1214`), NVIDIA NVLabs (`SoloSpec`), NVIDIA Hyperflare (`NVIDIA/hyperflare-inference`), Local Inference Lab (`hyperflare-recipes` and `flashinfer`/`b12x`), Luke Alonso (`lukealonso`), Martin Vit (`voipmonitor`), and NVIDIA Nemotron open post-training datasets. See [Credits](#credits) and [`CREDITS.md`](CREDITS.md).

This repository publishes a prepared **Hyperflare (Flare)** runtime package for **DeepSeek-V4.1-Flash-1214** equipped with the **LocalSpark** lossless speculative decoder, built for four-GPU tensor-parallel serving on NVIDIA RTX PRO 6000 Blackwell (`gb202`, SM120) GPUs. Flare is a native Rust inference runtime (`NVIDIA/hyperflare-inference`). Each hardware revision contains prepared weights, compiled SM120 CUDA kernels, captured execution graphs (135 graphs/rank), and signed package metadata. Loading runs directly on the GPU with no Python and no runtime compilation. Transformers, vLLM, SGLang, and llama.cpp cannot load this format.

All 40 target transformer layers, vision tower weights, and Engram tables of `DeepSeek-V4.1-Flash-1214` remain strictly frozen. LocalSpark replaces only the speculative proposal side with a **GlobalKVTap read-only global KV cross-attention bridge** (16 heads, `rank=256` inside `mtp.2`, attending into target layer 20's frozen compressed global KV cache via layer 36's already-computed top-512 sparse DSA indices with zero extra KV VRAM and zero extra TP4 AllReduce), an **online-distilled MTP backbone**, a **16-node depth-8 Markov-fused LiteTree head**, and **nine custom SM120 Blackwell tree, KV-tap, and DSMEM PDL router kernels**. Verification runs exact multi-rank vocabulary-parallel rejection sampling in Flare, preserving the exact target output distribution at default `temperature=1.0`, `top_p=1.0`.

The package supports text and images, up to **64 concurrent requests**, **1,048,576 tokens** per request (`21,175,296` KV cache tokens pooled across 4x 96 GiB cards at `76.61 GiB/GPU` loaded), and serves an OpenAI-compatible API.

![LocalSpark Architecture](assets/localspark_architecture.png)

## Benchmark Summary (4x RTX PRO 6000 Blackwell SM120 TP4, Default `T=1.0`)

Measured on four RTX PRO 6000 Blackwell GPUs (GPUs 0 and 2 Max-Q at 300 W; GPUs 1 and 4 Workstation Edition at 450 W), PCIe `RO=1`, Engram tables in host RAM (~189 GiB), seven MTP draft tokens per round with adaptive verification (`--mtp-draft-tokens 7 --mtp-adaptive-verification --mtp-max-verification-token-budget 128`), and default sampling (`temperature=1.0`, `top_p=1.0`).

![Sustained Decode Scaling](assets/throughput_scaling.png)

| Measurement | Stock 1214 (`alpha=1.0`) | LocalSpark (`alpha=1.0`, `b128`) | LocalSpark (`alpha=0.5`, `b128`) |
| --- | --- | --- | --- |
| Sustained decode 0K, `C=1` | `421.4 tok/s` | `445.7 tok/s` (`+5.77%`) | `438.5–459.5 tok/s` (`+9.04%` peak) |
| Sustained decode 0K, `C=2` | `683.1 tok/s` | `697.2 tok/s` (`+2.06%`) | `641.7 tok/s` (`b256`) |
| Sustained decode 0K, `C=4` | `920.5 tok/s` | `939.8 tok/s` (`+2.10%`) | `872.5 tok/s` (`b256`) |
| Sustained decode 0K, `C=8` | `1,227.4 tok/s` | `1,257.2 tok/s` (`+2.43%`) | `1,174.3 tok/s` (`b256`) |
| Sustained decode 0K, `C=16` | `1,787.2 tok/s` | `1,794.5 tok/s` (`1,839.8` `b256`) | `1,790.5 tok/s` (`b256`) |
| Sustained decode 0K, `C=32` | `2,481.5 tok/s` | `2,551.5 tok/s` (`2,570.9` `b256`) | `2,440.8 tok/s` |
| Sustained decode 0K, `C=64` | `3,397.8 tok/s` | `3,503.3 tok/s` (`+3.10%`) | **`3,516.7 tok/s`** (`+3.50%`) |
| Sustained decode 32K, `C=1` | `405.6 tok/s` | `411.9 tok/s` (`423.2` `b256`) | **`439.8 tok/s`** (`+8.43%`) |
| Sustained decode 32K, `C=64` | `3,342.2 tok/s` | `3,443.6 tok/s` (`+3.03%`) | **`3,469.7 tok/s`** (`+3.81%`) |
| Cold prefill 8K / 32K / 64K / 128K (wall) | N/A | `46.2K / 59.9K / 61.2K / 61.0K tok/s` | `46.2K / 59.9K / 61.2K / 61.0K tok/s` |
| Held-out 60-prompt stratified (`C=1`, 6/6 domains) | `463.6 tok/s` (`d7 16.8%`) | `474.7 tok/s` (`-438 us/st`, `d7 48.8%`) | **`493.5 tok/s`** (`+6.45%`, `d7 47.7%`) |
| Held-out 60-prompt stratified (`C=60`) | `2,026.0 tok/s` (`66.5%` raw) | **`2,043.5 tok/s`** (`73.7%` raw, `d7 56.3%`) | `2,019.8 tok/s` (`67.1%` raw) |
| HTML Tetris 1s burst (`Think-ON high`, 5 runs) | `998.4` best / `978.0` med | **`1,024.1` best / `1,017.1` med** (`-192 us/st`) | N/A |
| HTML Tetris 1s burst (`Think-OFF`, 5 runs) | `1,007.3` best / `999.8` med | `1,003.5` best / `992.5` med (`957.8` best gen) | N/A |

![Held-Out 60-Prompt Comparison](assets/heldout_60_comparison.png)

![Tetris 1s Burst and Depth Acceptance](assets/tetris_1s_burst.png)

## Lossless Quality & Stress Qualification (`T=1.0`)

![Lossless Quality and Stress Verification](assets/lossless_quality_gate.png)

- **Agentic tool-call & multi-turn release gate (`C=30`):** `240/240 PASS` in `74.4s` (`100%` tool calls on all tool round-trip, error-recovery, custom free-text, and parallel tool cases; `30/30` on all streamed DSV4.1 edge cases).
- **BFCL v4 7-category release gate (`C=30`, `T=1.0`):** `82.80%` mean vs Stock 1214's `81.59%` (`+1.20` pp unrounded), `0` inference errors (`simple_python` `91.00%`, `multiple` `94.00%`, `parallel` `90.50%`, `parallel_multiple` `83.00%`, `irrelevance` `68.75%`, `live_simple` `79.84%`, `multi_turn_base` `72.50%`).
- **Back-to-back reasoning profiles (`C=30`, `T=1.0`):** LAVD `30/30 EXACT`, Estonia `30/30 PASS`, Hotel Lights `30/30 EXACT` (`90/90` total, `0` truncations).
- **MMLU-Pro 200 questions (`C=64`, `T=1.0`):** `89.50%` (`179/200`, Wilson 95% CI `84.48%–93.03%`, `0` truncations).
- **Multimodal vision (`C=1` & `C=4`):** `8/8` concurrent `C=4` batch PASS (`3.04s`), `1024p` and `2048p` OCR and multi-image diff PASS (`12/13` overall, `0` server errors).
- **Server audit:** `4,893/4,893` requests completed (`2,382,484` generated tokens), zero panics, zero CUDA errors, zero cross-rank divergence.

See the `gb202` hardware revision `README.md` for download, installation, and launch instructions.

## Credits

- **Base model:** DeepSeek-V4.1-Flash-1214 by DeepSeek AI ([`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214), MIT License). All 40 target transformer layers, Sparse-MLA weights, routed and shared MoE experts, vision tower, Engram embedding tables, tokenizer, chat template, and initial MTP and Markov heads come from this release. Target backbone weights remain strictly frozen in LocalSpark.
- **SoloSpec foundation:** NVIDIA NVLabs SoloSpec ([`NVlabs/SoloSpec`](https://github.com/NVlabs/SoloSpec), MIT License, Hao Guo and collaborators, referenced at commit `054ba23889a14c2757ccd1f12d75d0833759fdb0`). LocalSpark builds on SoloSpec's expected-length speculative training objective and LiteTree branching verification concept, adapting and extending them from dense LoRA self-speculation into a dedicated Multi-Token Prediction (MTP) + GlobalKVTap + Markov-coupled tree speculator for sparse MoE models.
- **Serving runtime:** Hyperflare (Flare), [`NVIDIA/hyperflare-inference`](https://github.com/NVIDIA/hyperflare-inference) (Apache-2.0), developed by NVIDIA Hyperflare contributors together with Luke Alonso, Martin Vit (`voipmonitor`), Jason Cook, and community contributors. Exact packed verification graph selection, adaptive prefix scoring, and multi-rank rejection sampling are provided by Flare.
- **Model recipes, lossless CSF encoding, and release layout:** Local Inference Lab ([`local-inference-lab/hyperflare-recipes`](https://github.com/local-inference-lab/hyperflare-recipes), Apache-2.0, base commit `58c86ad8f931b2b603a00323cc8a009b7f67c981`; lossless CSF MXFP4 block-scale encoding `row-base-offset1-u24-exceptions/1`; `llm-inference-bench v0.9.2`; and the multi-branch Flare Hugging Face release layout established in [`local-inference-lab/DeepSeek-V4.1-Flash-1017-FLARE`](https://huggingface.co/local-inference-lab/DeepSeek-V4.1-Flash-1017-FLARE)).
- **SM120 kernels and PCIe TP4 collectives:** `b12x` and FlashInfer by Luke Alonso (`lukealonso`) and Local Inference Lab ([`local-inference-lab/flashinfer`](https://github.com/local-inference-lab/flashinfer), Apache-2.0, base commit `9c1dd0ac88f26a2f74b3438ecb57a5540439ac6f`), with Martin Vit (`voipmonitor`) for split-lagged mHC overlapped with PCIe AllReduce, compact prequantized W4A8 MoE kernels, fused RoPE registration, BF16 TC-GEMV split-K kernels, and SM120 PCIe TP4 `RO=1` collective optimizations.
- **Training prompt sources:** NVIDIA Nemotron open post-training and cascade prompt collections: [`nvidia/Nemotron-Post-Training-Dataset-v2`](https://huggingface.co/datasets/nvidia/Nemotron-Post-Training-Dataset-v2) (`math`, `code`, `chat`, `stem` splits), [`nvidia/Nemotron-Cascade-2-SFT-Data`](https://huggingface.co/datasets/nvidia/Nemotron-Cascade-2-SFT-Data), and [`nvidia/Nemotron-Cascade-2-RL-data`](https://huggingface.co/datasets/nvidia/Nemotron-Cascade-2-RL-data), subject to each dataset's upstream NVIDIA Open Data / CC-BY license terms. Online target completions were generated directly by DeepSeek-V4.1-Flash-1214.
- **LocalSpark architecture, online distillation recipe, SM120 tree/router fusions, evaluation, and packaging:** Brandon M. Music (Local Inference Lab). Original contributions include the GlobalKVTap zero-VRAM, zero-AllReduce read-only 16-head (`rank=256`) cross-attention bridge inside `mtp.2` into target layer 20's frozen compressed global KV cache via layer 36's top-512 sparse DSA indices, joint Markov-coupled expected-length and cross-entropy distillation (`q_markov` EL + CE) with a 16-node depth-8 Markov-fused LiteTree head, SM120 DSMEM cluster split-K with Programmatic Dependent Launch (`PDL`) in `FusedRouterTopK`, fused ancestor tree scoring and merge, pinned hierarchical tree newest blocks, overlapped tree Engram hash copy, fused tree broadcast pack/unpack, GlobalKVTap O-up epilogue and gathered KV-index scatter kernels, fused draft collapse RMSNorm, and end-to-end lossless Flare qualification on 4x RTX PRO 6000 Blackwell TP4.
