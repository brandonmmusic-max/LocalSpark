# LocalSpark Flare v0.7.5 Rebase, Wave-1B SM120 Kernels & Step-Overhead Forensics

This note summarizes:
1. The four Pareto-gated, single-commit **Wave-1B FlashInfer (`b12x`) SM120 kernel clusters** extracted from `flashinfer_b12x_sm120_localspark.patch` onto `local-inference-lab/flashinfer@2a609f33da9d1704204503b8eb5a30cceb9d9133` and verified live on an NVIDIA GeForce RTX 5090 (SM120, 170 SMs).
2. A **code-level forensic breakdown of LocalSpark step overhead** (showing `GlobalKVTap` itself costs only ~42 us/step, with ~13.6 MB replicated weights and 0 collectives).
3. The **modular Flare v0.7.5 rebase** of `solodspark`, `GlobalKVTap`, and lazy `LiteTree` onto `local-inference-lab/hyperflare-recipes@ba5776820a0dca643d7e05670f39bd5b9db4b3a6` (conflict-free with `--steering-sidecar` and `REC#485`).

---

## 1. Wave-1B SM120 FlashInfer Clusters (Base `2a609f33da9d1704204503b8eb5a30cceb9d9133`)

All four clusters are independent single-commit branches on `jcartu/flashinfer` (preserving `Author: Brandon M. Music`, `Co-authored-by: Joshua Cartu`, DCO `Signed-off-by`) and are also mirrored as `git format-patch` files in `kernels/patches/wave1b/`. All four apply cleanly individually or stacked together, and the full 4-patch stack merges cleanly with `FI#541`, `FI#571`, and `FI#572`.

### Branch & Compare Links

| Cluster | Branch (`jcartu/flashinfer`) | Patch File (`kernels/patches/wave1b/`) | 1-Commit GitHub Compare | Diff Stat |
|---|---|---|---|---|
| **A: mHC Split-Lagged Dense MXFP8** | `b12x-sm120-mhc-split-lagged-mxfp8` | `01-wave1b-a-mhc-split-lagged-mxfp8-dense.patch` | [compare](https://github.com/local-inference-lab/flashinfer/compare/main...jcartu:flashinfer:b12x-sm120-mhc-split-lagged-mxfp8) | 4 files (+468 / -100) |
| **C: SM120 GEMM / Stream-K / Quant** | `b12x-sm120-gemm-quant-streamk` | `02-wave1b-c-gemm-quant-sm120-tuning.patch` | [compare](https://github.com/local-inference-lab/flashinfer/compare/main...jcartu:flashinfer:b12x-sm120-gemm-quant-streamk) | 21 files (+800 / -321) |
| **D: Compressed-Sparse MLA (`r>=64`)** | `b12x-sm120-mla-dsa-r64` | `03-wave1b-d-compressed-sparse-mla-sm120-r64.patch` | [compare](https://github.com/local-inference-lab/flashinfer/compare/main...jcartu:flashinfer:b12x-sm120-mla-dsa-r64) | 7 files (+302 / -31) |
| **E: Compact W4A8 MoE (`M<=8`) & Prefill** | `b12x-sm120-w4a8-moe-tuning` | `04-wave1b-e-w4a8-moe-sm120-tuning.patch` | [compare](https://github.com/local-inference-lab/flashinfer/compare/main...jcartu:flashinfer:b12x-sm120-w4a8-moe-tuning) | 18 files (+547 / -115) |

One-liner to fetch any branch directly into a `flashinfer` checkout:

```bash
git fetch https://github.com/jcartu/flashinfer.git \
  b12x-sm120-mhc-split-lagged-mxfp8 \
  b12x-sm120-gemm-quant-streamk \
  b12x-sm120-mla-dsa-r64 \
  b12x-sm120-w4a8-moe-tuning
```

### Live SM120 RTX 5090 (170 SMs) CUPTI A/B & Pytest Results

| Cluster | Pareto Guard / Key Design | Measured SM120 CUPTI Speedups vs `2a609f33d` | Parity & Pytest |
|---|---|---|---|
| **A (mHC)** | Packs UE8M0 dense scales directly in split-lagged mHC & cluster AllReduce; fills unused M-tail with UE8M0 127 | Simulated AR fused dense MXFP8 (`M=1..64`): **1.156x to 1.303x** (`W=4 H=4096 M=4` RSAG `3.23 -> 2.48 us`, **1.303x**; `W=2 H=5120 M=4` Lamport `3.26 -> 2.59 us`, **1.259x**). Local `post_y_norm` dense (`M=1..64`): **1.162x to 1.265x** (`H=5120 M=16` `3.01 -> 2.40 us`, **1.253x**). | 148/148 bitwise exact (`90/90` BF16, `18/18` FP32/pre-only, `40/40` AR dense); 233 GPU + 394 CPU tests pass |
| **C (GEMM / Quant)** | `128x256` BK64 Stream-K for large MXFP8 prefill with unified lowering/scratch/identity & DP fallback on tight/owned workspaces; scratch-free default SwiGLU-down (`allow_128x256=False`); extended MXFP8 A16 TC-GEMV decode window | `blockscaled.mm` prefill (`M=4096`): **1.427x cold / 1.355x warm** (`4096x7168x8192`) and **1.418x cold / 1.417x warm** (`4096x4096x16384`). MXFP8 A16 decode (`M=48, N=4096, K=5120`): **2.608x warm / 2.255x graph**; (`M=1, N=2560, K=5120`): **1.294x warm / 1.224x graph**. `wo_projection` prefill: **1.121x to 1.463x warm** (`1.455x graph`). `bf16_gemv` (`1x4096x20480`): **1.016x warm**. | `cos_sim >= 0.99857` (1.0 on BF16 GEMV); **556 GPU** + **2,752 CPU** tests pass (0 failed) |
| **D (MLA / DSA)** | Gates SM120 DeepSeek-V4.1 single-pass autotuner & fused MXFP8 WO / inv-RoPE decode at `rows >= 64` (eliminating small-batch `rows < 64` split-K regressions); adds prefill PDL to preparation cache key (contract v10) | `rows >= 64` Arm 1 (single-pass vs split-K): **1.131x to 1.491x graph** (`1.209x to 1.514x warm`). Arm 2 (fused MXFP8 WO): **1.205x to 1.458x graph** (5/5 bitwise 0-ULP). Arm 3 (fused inv-RoPE): **1.405x to 1.541x graph** (`1.553x warm`, 4/4 values 0-ULP). | 9/9 fused outputs 0-ULP exact; **171 GPU** + **320 CPU** tests pass (0 failed); `rows=1..63` reject & `64/128` admit verified |
| **E (W4A8 MoE)** | Scopes compact SiLU micro `N64/1/1` default strictly to `M <= 8` (eliminating `-4.6%` `M=16` cold regression); extends 4-CTA split-K & grouped prequantized capacity to `M <= 512`; races 8 P1/P2 CSF prefill schedules (3x smaller search space) in policy bits 49 to 51 | Compact BF16 defaults: `M=1` **1.061x warm** (`22.98 -> 21.66 us`), `M=4` **1.013x**, `M=8` **1.005x**, `M=16` **1.000x** (neutral), `M=512..513` **1.043x to 1.044x warm**. MXFP8 prequant (`M=129..513`): **1.035x to 1.042x cold**. Compact promotion (`M=129, 256`): **1.083x to 1.089x cold** MXFP8. | `cos_sim >= 0.999996`; **666 GPU** + **749 CPU** tests pass (0 failed) |

### Note on Asymmetric PCIe `skip_rank` (Cluster B, Held Out of Wave-1B)
We also tested the asymmetric-link PCIe `skip_rank` cluster (`kernels/patches/_skip_rank.py`, rebased on `2a609f33d` with default `off` and preserving residency gates) on a symmetric 4x RTX PRO 6000 Gen5 x16 rig across `M=1..4096` (`10 KiB..40 MiB`, 5 collective modes). All 3 arms (`off`, `auto`, forced `skip=2`) were **100% bit-exact** (`rtol=0, atol=0`), and `auto` matched `off` (`0.980x to 1.017x`, `1.000x` at `10M..40M`). Forced `skip=2` on a symmetric Gen5 x16 rig confirmed the expected negative control (`0.753x to 0.863x` for `M >= 4`), and also flagged that the hardcoded `512x64` wide-grid override on `skip_rank >= 0` (`>= 40 KiB`) ran `8% to 13%` slower than `256x16` (`2,548 us` vs `2,260 us` at `40 MiB`), with periodic `twoshot-pull` latency spikes at `M=2, 8, 32, 128`. Accordingly, Cluster B is intentionally held out of this PR until validated on a physically degraded (`Gen4`/`x8`) 4-GPU rig.

---

## 2. Step-Overhead Forensic Breakdown (Why `GlobalKVTap` Is Only ~42 us/step)

Tracing a fixed-width `B=1, W=8` SoloDSpark tree round against a stock packed DSpark `W=8` round shows that **`GlobalKVTap` itself is very cheap (~42 us/step total)** and is **not** the primary source of fixed-width per-step overhead:

| Overhead Group (Fixed-Width `B=1, W=8` Tree Round vs Stock Packed DSpark) | Central Est. | Range | Breakdown |
|---|---:|---:|---|
| **Target-side GlobalKVTap** (L36 selection capture + commit + rank-0 broadcast) | **~12 us** | 9 to 16 us | 1 clone (`[8, 512]` int32 = 16 KB) + 2 small kernels + 1 small all-gather (chain path commits directly with 0 broadcast) |
| **Draft-side GlobalKVTap** (`mtp.2` cross-attention tail, `rows <= 32`) | **~30 us** | 20 to 40 us | ~9 launches, **13.6 MB** BF16 weights replicated per rank (~8.2 us at 1.65 TB/s), **0 collectives** |
| **Unfused PyTorch round prologue & post-verify glue** | **~95 us** | 65 to 130 us | ~80 tiny eager/captured PyTorch elementwise/gather ops vs Flare v0.7.5's single fused `Metadata.pack_verify` prologue (`#462`) |
| **Target tree-verify structure + extra draft row** | **~85 us** | 58 to 125 us | 16 serial `_fused_score_and_merge_tree_ancestors` + `_pin_tree_candidates` launches across 8 index layers (~70 us) + 1 extra draft row (`block_len=8` vs `7`, ~15 us) |
| **VP Markov shortlists (net of stock Markov)** | **~60 us** | 35 to 90 us | 28 kernels + **7 serial per-depth PCIe all-gathers** |
| **LiteTree head, tree build, broadcast, Engram, verifier, fork/join** | **~124 us** | 65 to 185 us | Aux-stream fork/join exposure (~25 us), LiteTree critical-path tail (~25 us), FP64 best-first lattice build (~20 us), path commits (~20 us), tree broadcast (~12 us), early Engram/pack (~12 us), verifier delta (~10 us) |
| **Code-attributed sum (same base)** | **~405 us** | 260 to 590 us | Residual gap (~150 us vs a v0.7.5 stock reference) matches the pre-v0.7.5 base gap (`58c86ad8` lacks v0.7.5 persistent megakernels, fused verify prologue, split-SWA H24 staging, and canonical presplit) |

### Highest-Leverage Next Optimizations (Zero Checkpoint Format Changes)
1. **Rebase onto Flare v0.7.5** (this work for the chain + `GlobalKVTap` subset; keep v0.7.5 megakernels and fused prologue when porting tree verification).
2. **Fuse the ~80-op SoloDSpark round prologue/epilogue** into a single Triton kernel mirroring `Metadata.pack_verify` (**~60 to 110 us**).
3. **Widen `SOLODSPARK_TREE_WIDTHS` to `{4, 5, 6, 7, 8}`** so adaptive verification never over-verifies (**~50 to 120 us** under adaptive verification).
4. **Coalesce the 7 serial VP Markov shortlist all-gathers** into one draft-logit shard gather + local shortlist build (**~30 to 50 us**).
5. **Fuse `_pin_tree_candidates` into `_fused_score_and_merge_tree_ancestors`** and hoist topology-only plan work across the 8 index layers (**~20 to 30 us**).

---

## 3. Modular Flare v0.7.5 Rebase (`hyperflare-recipes@ba577682`)

`kernels/patches/hyperflare_recipes_localspark_v075.patch` (with standalone modules mirrored under `kernels/hyperflare_recipes/` and CPU contract tests in `kernels/tests/test_deepseek41_solodspark_v075.py`) provides a clean, modular rebase onto `local-inference-lab/hyperflare-recipes@ba5776820a0dca643d7e05670f39bd5b9db4b3a6`:

- **Included & verified on CPU:**
  - `--speculative-method solodspark` + `--solodspark-checkpoint` CLI, manifest `DRAFT_WEIGHT` digest, and v1 checkpoint layout / `mtp_merged` overlay (supporting both FP8 and BF16 overlays over block-FP8 linear projections as well as `load_tensor` / `load_padded_tensor` modules).
  - Full `GlobalKVTap` module (`recipes/deepseek41/global_kv_tap.py`), Layer-36 pre-`_map_indexed_once` logical record index handoff (safe when `dedup_map_indexed=True` on both standard attention and `pipelined_attn == "mla_wo"`), direct chain commit with zero broadcast, and properly anchored `ExternalStream` `_lower_storage` dependencies.
  - Lazy-imported `components/litetree_solodspark.py` and `components/prediction_carry.py` (zero custom ops registered on stock exports; `ExternalStream` fork dependencies anchored).
- **Compatibility:** Zero behavioral/identity change on stock DSpark, DFly2, or `--steering-sidecar`; composes cleanly with `--steering-sidecar`; conflict-free `git merge-tree` with `REC#485` (W4A8 persistent megakernel inline steering).
- **CPU Verification:** **123 passed, 2 skipped** (CUDA parity tests) across `test_deepseek41_solodspark_v075.py`, `test_external_stream_anchoring.py`, `test_deepseek41_hosts.py`, `test_deepseek41_staged.py`, `test_deepseek41_zero_abi_vram_diet.py`, and `test_steering_sidecar.py`; Ruff `E9,F63,F7,F82` and `py_compile` clean across all 12 touched Python modules.
- **Applying the v0.7.5 recipes rebase onto `hyperflare-recipes@ba5776820a`:**
  ```bash
  git clone https://github.com/local-inference-lab/hyperflare-recipes.git
  git -C hyperflare-recipes checkout ba5776820a0dca643d7e05670f39bd5b9db4b3a6
  git -C hyperflare-recipes apply /path/to/LocalSpark/kernels/patches/hyperflare_recipes_localspark_v075.patch
  cp /path/to/LocalSpark/kernels/hyperflare_recipes/components/{litetree_solodspark.py,prediction_carry.py} \
    hyperflare-recipes/hyperflare_recipes/components/
  cp /path/to/LocalSpark/kernels/hyperflare_recipes/recipes/deepseek41/{global_kv_tap.py,solodspark_weights.py} \
    hyperflare-recipes/hyperflare_recipes/recipes/deepseek41/
  cp /path/to/LocalSpark/kernels/tests/test_deepseek41_solodspark_v075.py \
    hyperflare-recipes/tests/recipes/
  ```
- **Explicitly deferred (tracked as next step):**
  - Branching tree verification rounds for `B <= 2` (`attention.py`, `engram.py`, `decoder.py`, `solodspark.py` ~6,000 lines, designed to preserve v0.7.5 megakernels and fused prologues). In this rebase commit, all batch sizes run packed DSpark verification chains with `GlobalKVTap` active for `B < 16`.
  - Live multi-GPU export and serving qualification on SM120 hardware.
