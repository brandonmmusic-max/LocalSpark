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
- gb202
- tensor-parallel
- vision
---

# DeepSeek-V4.1-Flash-1214 LocalSpark on 4x RTX PRO 6000 Blackwell (`gb202`)

Run this prepared **Hyperflare (Flare) v0.7.7** runtime package on **four NVIDIA SM120 GPUs with 96 GiB VRAM each** (`gb202`). It supports **64 concurrent requests**, **seven MTP draft tokens per round** with adaptive packed verification (`W=1..8`), text and image input (`image-concurrency 4`), and a **1,048,576-token per-request context limit**. Serving uses Flare's native Rust runtime without Python or runtime compilation.

Training and distillation compute for this release was generously donated by **Lambda Labs** (`8x NVIDIA H100 80GB SXM5`).

Built with DeepSeek AI (`DeepSeek-V4.1-Flash-1214`), NVIDIA NVLabs (`SoloSpec`), NVIDIA Hyperflare (`NVIDIA/hyperflare-inference`), Local Inference Lab (`hyperflare-recipes` and `flashinfer`/`b12x`), Luke Alonso (`lukealonso`), Martin Vit (`voipmonitor`), NVIDIA Nemotron open post-training datasets, and compute donated by Lambda Labs. See [`CREDITS.md`](CREDITS.md) and the `main` branch model card.

Routed MXFP4 expert weights preserve their exact E8M0 block scales in Local Inference Lab's lossless CSF encoding (`row-base-offset1-u24-exceptions/1`). Sparse-MLA executes in BF16 compute with FP8 KV cache compression (`75.27 GiB/GPU` loaded across `137` captured graphs/rank, `22,174,208` pooled KV cache tokens, ~58.5 s cold boot from NVMe). The LocalSpark MTP + GlobalKVTap draft head (read-only 16-head `rank=256` cross-attention into target layer 20's frozen compressed global KV cache via layer 36's top-512 sparse indices, adding zero KV VRAM and zero TP AllReduce) uses NVFP4 with FP8 `32x32` merged weights, and the Markov + 8-node depth-7 LiteTree head runs in FP8 with 2-kernel vocabulary-parallel exact rejection sampling.

## Hardware & Host Requirements

- Linux x86-64 with glibc 2.39 or newer (Ubuntu 24.04 / Debian 13) and working CUDA peer-to-peer access across all four SM120 GPUs.
- `NVreg_EnablePCIERelaxedOrderingMode=1` enabled for PCIe P2P collectives (`RO=1`).
- Fast local NVMe storage for the prepared package (`model.safetensors`, `weights/`, `deployments/`) plus download cache headroom.
- Host RAM: at least **320 GiB** to keep the ~189 GiB Engram tables resident in RAM (`--embedding-table-storage ram`, ~58.5 s startup from NVMe), or `--embedding-table-storage disk` on lower-RAM hosts.

## Launch Command (Hyperflare v0.7.7)

Lift locked memory (`ulimit -l unlimited`) and launch Flare against `model.safetensors` using default adaptive verification (`alpha=1.0`), which delivers the balanced head-to-head sweep across `0K` through `256K` (`450.0 tok/s` `0K C=1`, `449.0 tok/s` `32K C=1`, `3,517.3 tok/s` `0K C=64`, `2,404.3 tok/s` `256K C=32`, `2,318.4 tok/s` `eval_60 C=60`, `2,691.7 tok/s` `eval_210 C=60`):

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

See the `main` branch `README.md` and `CREDITS.md` for full head-to-head benchmarks (`0K` to `256K`, `eval_60`, `eval_210`), SM120 latency breakdown, training curves, and complete attributions.
