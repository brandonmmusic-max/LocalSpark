---
base_model: deepseek-ai/DeepSeek-V4.1-Flash-1214
base_model_relation: adapter
license: apache-2.0
pipeline_tag: image-text-to-text
tags:
- flare
- hyperflare
- localspark
- mxfp4
- csf
- nvfp4
- fp8
- mxfp8
- gb202
- tensor-parallel
- vision
---

# DeepSeek-V4.1-Flash-1214 LocalSpark v4 on 4x RTX PRO 6000 Blackwell (`gb202`)

Run this prepared, signed, and anonymously verified **Hyperflare (Flare) v0.7.7** runtime package (`gb202-tp4-202612201558`, `gb202` commit `0577c56a3812192b7406df094ea063be3b2735e4`, `core_sha256` `93e651100c5b759250d8e466af165cbcb2d47708c86ffedea5fe02e89be833a0`, `196` companions verified) on **four NVIDIA SM120 GPUs with 96 GiB VRAM each** (`gb202`). It supports **64 concurrent requests**, **seven MTP draft tokens per round** with adaptive packed verification (`W=1..8`), text and image input (`image-concurrency 4`), and a **1,048,576-token per-request context limit**. Serving uses Flare's native Rust runtime without Python or runtime compilation.

Training, Stage-0 initialization, ablation, and online evaluation compute (`8x NVIDIA H100 80GB SXM5`) was generously donated by **Lambda Inc.** The `L36_widen8` sparse-index right-widening mechanism implements the idea proposed by **Repne Scasb on Discord** of right-widening sparse indexer top-k peaks for multi-token suffix coverage.

Built with DeepSeek AI (`DeepSeek-V4.1-Flash-1214`), NVIDIA NVLabs (`SoloSpec`), NVIDIA Hyperflare (`NVIDIA/hyperflare-inference`), Local Inference Lab (`hyperflare-recipes` and `flashinfer`/`b12x`), Luke Alonso (`lukealonso`), Martin Vit (`voipmonitor`), Fraser Price (SM120 persistent post-attention decode kernel architecture and vocabulary-parallel speculative block sampling), Repne Scasb on Discord (`L36_widen8` right-widening idea), NVIDIA Nemotron open post-training datasets, and compute donated by Lambda Inc. See [`CREDITS.md`](CREDITS.md) and the `main` branch model card.

Routed MXFP4 expert weights preserve their exact E8M0 block scales in Local Inference Lab's lossless CSF encoding (`row-base-offset1-u24-exceptions/1`). Sparse-MLA executes in BF16 compute with FP8/NVFP4 KV cache compression (`75.84 GiB/GPU` loaded across `137` captured graphs/rank, `548` uploaded graphs total, `22,112,512` pooled KV cache tokens, `172,754` KV pages, `5,232` shared snapshot slots, ~`54.8 s` cold boot from NVMe). The LocalSpark v4 MTP + `pre_mtp1_ffn` `GlobalKVTap` draft stack (read-only 16-head `rank=256` cross-attention inside `mtp.1` into target layer 20's frozen compressed global KV cache via score-ranked `L36_widen8` sparse indices, adding zero KV VRAM, zero extra indexer FLOPs, and zero TP AllReduce) uses `1x32` MXFP8 QAT merged `mtp.{1,2}` shared-FFN weights, and the Markov + recalibrated 8-node depth-7 LiteTree head runs in FP8 with 2-kernel vocabulary-parallel exact rejection sampling.

## Hardware & Host Requirements

- Linux x86-64 with glibc 2.39 or newer (Ubuntu 24.04 / Debian 13) and working CUDA peer-to-peer access across all four SM120 GPUs.
- `NVreg_EnablePCIERelaxedOrderingMode=1` enabled for PCIe P2P collectives (`RO=1`).
- Fast local NVMe storage for the prepared package (`model.safetensors`, `weights/`, `deployments/`) plus download cache headroom.
- Host RAM: at least **320 GiB** to keep the `188.8 GiB` Engram tables resident in RAM (`--embedding-table-storage ram`, ~`54.8 s` startup from NVMe), or `--embedding-table-storage disk` on lower-RAM hosts.

## Launch Command (Hyperflare v0.7.7)

Lift locked memory (`ulimit -l unlimited`) and launch Flare against `model.safetensors` using default adaptive verification (`alpha=1.0`), winning `20/24` valid decode and held-out cells vs Native DSpark (`447.8 tok/s` `0K C=1`, `1,000.6 tok/s` `0K C=4`, `3,578.0 tok/s` `0K C=64`, `3,509.7 tok/s` `32K C=64`, `453.3 tok/s` `256K C=1`, `2,426.0 tok/s` `256K C=32`, `2,334.8 tok/s` `eval_60 C=60`):

```sh
flare run ./model.safetensors \
  --gpus 0,1,2,3 \
  --host 127.0.0.1 \
  --port 8000 \
  --served-model-name DeepSeek-V4.1-Flash-1214 \
  --max-concurrency 64 \
  --mtp-draft-tokens 7 \
  --mtp-adaptive-verification \
  --scheduler-policy balanced \
  --embedding-table-storage ram \
  --prefix-cache-memory 64G \
  --prefix-cache-background-batch-bytes 16M \
  --queue-capacity 1024
```

Keep `model.safetensors`, all files under `weights/` and `deployments/`, and `publisher.json` together with their original filenames. Verify the package offline with:

```sh
flare inspect ./model.safetensors --publisher-keys ./publisher.json
```

See the `main` branch `README.md` and `CREDITS.md` for full head-to-head benchmarks (`0K` to `256K`, `eval_60`, `eval_210`), H100 ablation results, SM120 latency breakdown, verification scope, and complete attributions.
