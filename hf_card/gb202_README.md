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

Run this prepared **Hyperflare (Flare)** runtime package on **four NVIDIA SM120 GPUs with 96 GiB VRAM each** (`gb202`). It supports **64 concurrent requests**, **seven MTP draft tokens per round** with adaptive packed verification (`W=1..8`), text and image input (`image-concurrency 4`), and a **1,048,576-token per-request context limit**. Serving uses Flare's native Rust runtime without Python or runtime compilation.

Routed MXFP4 expert weights preserve their exact E8M0 block scales in Local Inference Lab's lossless CSF encoding (`row-base-offset1-u24-exceptions/1`), Sparse-MLA executes in BF16 compute with FP8 KV cache compression (`76.57 GiB/GPU` loaded at `budget=128`, `21,226,368` pooled KV cache tokens), the LocalSpark MTP + GlobalKVTap draft head (read-only 16-head `rank=256` cross-attention into target layer 20's frozen compressed global KV cache via layer 36's top-512 sparse indices, adding zero KV VRAM and zero TP AllReduce) uses NVFP4 with FP8-E8M0 merged weights, and the Markov + 16-node depth-8 LiteTree head runs in FP8 with vocabulary-parallel exact sampling.

## Hardware & Host Requirements

- Linux x86-64 with glibc 2.39 or newer (Ubuntu 24.04 / Debian 13) and working CUDA peer-to-peer access across all four SM120 GPUs.
- `NVreg_EnablePCIERelaxedOrderingMode=1` enabled for PCIe P2P collectives (`RO=1`).
- Fast local NVMe storage for the prepared package (`model.safetensors`, `weights/`, `deployments/`) plus download cache headroom.
- Host RAM: at least **320 GiB** to keep the ~189 GiB Engram tables resident in RAM (`--embedding-table-storage ram`, ~58 s startup from NVMe), or `--embedding-table-storage disk` on lower-RAM hosts.

## Launch Commands

Lift locked memory (`ulimit -l unlimited`) and launch Flare against `model.safetensors`:

```sh
# Peak single-stream and full-batch throughput:
# 493.5 tok/s held-out 60-prompt C=1, 439.8 tok/s 32K C=1, 3,516.7 tok/s 0K C=64, 3,469.7 tok/s 32K C=64
flare run ./model.safetensors \
  --gpus 0,1,2,3 \
  --host 127.0.0.1 \
  --port 8000 \
  --served-model-name DeepSeek-V4.1-Flash-1214 \
  --max-concurrency 64 \
  --mtp-draft-tokens 7 \
  --mtp-adaptive-verification \
  --mtp-max-verification-token-budget 128 \
  --mtp-adaptive-verification-alpha 0.5 \
  --scheduler-policy balanced \
  --embedding-table-storage ram \
  --prefix-cache-memory 64G \
  --kv-cache-limit memory
```

For maximum throughput across mid-range concurrency (`C=2` through `C=32`) while retaining `+105.5 tok/s` at 0K `C=64` (`3,503.3 tok/s`) and `+24.3 tok/s` at 0K `C=1` (`445.7 tok/s`), set `--mtp-adaptive-verification-alpha 1.0` with `--mtp-max-verification-token-budget 128`.

Keep `model.safetensors`, all files under `weights/` and `deployments/`, and `publisher.json` together with their original filenames. See the `main` branch `README.md` and `CREDITS.md` for full benchmark tables, lossless qualification results, and attributions.
