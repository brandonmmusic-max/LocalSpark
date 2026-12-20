# LocalSpark

**Lossless Pre-FFN GlobalKVTap (`pre_mtp1_ffn`) + `L36_widen8` Right-Widening + Markov-Fused LiteTree Speculative Decoding for DeepSeek-V4.1-Flash-1214 on Hyperflare v0.7.7 (SM120 Blackwell TP4)**

LocalSpark is a zero-base-weight-change, mathematically lossless speculative decoding architecture, Stage-0/Stage-1 online distillation recipe, and SM120 Blackwell CUDA/Triton kernel stack for **DeepSeek-V4.1-Flash-1214** running on **Hyperflare (Flare) v0.7.7** across four NVIDIA RTX PRO 6000 Blackwell (`gb202`, SM120) GPUs in tensor-parallel (`TP4`) PCIe configuration.

Training, Stage-0 initialization, ablation, and online evaluation compute (`8x NVIDIA H100 80GB SXM5`) was generously donated by **Lambda Inc.** The `L36_widen8` sparse-index right-widening mechanism implements the idea proposed by **Repne Scasb on Discord** of right-widening sparse indexer top-k peaks for multi-token suffix coverage.

Built with DeepSeek AI (`DeepSeek-V4.1-Flash-1214`), NVIDIA NVLabs (`SoloSpec`), NVIDIA Hyperflare (`NVIDIA/hyperflare-inference`), Local Inference Lab (`hyperflare-recipes` and `flashinfer`/`b12x`), Luke Alonso (`lukealonso`), Martin Vit (`voipmonitor`), Fraser Price (SM120 persistent post-attention decode kernel architecture and vocabulary-parallel speculative block sampling), Repne Scasb on Discord (`L36_widen8` right-widening idea), NVIDIA Nemotron open post-training datasets, and compute donated by Lambda Inc. See [Credits](#credits) and [`CREDITS.md`](CREDITS.md).

> **Published signed package & standalone recipe:** The signed **LocalSpark v4** Flare `gb202` checkpoint (`gb202-tp4-202612201558`) is published and anonymously verified (empty trust store, `196` companions, both `v0.7.7` and stock `flare inspect`) at [`brandonmusic/DeepSeek-V4.1-Flash-1214-LocalSpark-FLARE`](https://huggingface.co/brandonmusic/DeepSeek-V4.1-Flash-1214-LocalSpark-FLARE) (`gb202` commit `0577c56a3812192b7406df094ea063be3b2735e4`, `core_sha256` `93e651100c5b759250d8e466af165cbcb2d47708c86ffedea5fe02e89be833a0`). Prior releases (**LocalSpark v3.1**, `gb202` commit `2560824a819d728257d1c305cafddc03bb3accbc`, and **LocalSpark v1**) are archived under [Prior Releases](#prior-releases-localspark-v31--v1). To adapt `GlobalKVTap`, `L36_widen8` right-widening, Stage-0 PCA + NoPE value-decoder initialization, and 98%-TV distillation to any other transformer whose MTP or draft head cannot read a global KV cache, see [`docs/GLOBAL_KV_TAP_RECIPE.md`](docs/GLOBAL_KV_TAP_RECIPE.md), [`training/global_kv_tap_reference.py`](training/global_kv_tap_reference.py), and [`training/v4/`](training/v4/README.md).

![LocalSpark v4 Architecture and SM120 Pipeline](assets/localspark_architecture.png)

## LocalSpark v4 Technical Specification

LocalSpark v4 keeps all 40 target transformer layers, vision tower weights, and Engram tables of `DeepSeek-V4.1-Flash-1214` strictly frozen and upgrades the speculative proposal path across five interacting architectural and optimization components:

1. **Upstream Pre-FFN `GlobalKVTap` Placement (`pre_mtp1_ffn` inside `mtp.1`):** Controlled zero-leakage cross-validation (`experiments/globalkvtap_placement_lab_20261219`) proved that placing `GlobalKVTap` after `mtp.2.ffn` (as in v3.1) injects un-denoised 512-slot cross-attention directly before `mtp.2.norm -> lm_head` and degrades held-out accuracy at both `r=256` and `r=512`. LocalSpark v4 moves the 7-tensor, 16-head (`rank=256`, `13.01 MiB/rank`) read-only bridge to `mtp.1.global_kv_tap` (`pre_mtp1_ffn`), injecting its residual uniformly across all 4 mHC lanes (`h_mid1 + delta.unsqueeze(2)`, eigenvalue-`1.0` transport through doubly-stochastic Sinkhorn `comb`) after `mtp.1.attn` and ahead of `mtp.1.ffn` (128 MXFP4 routed + shared experts), `mtp.2.attn`, and `mtp.2.ffn`. Replicated across TP4 ranks, it reads target **layer 20's frozen compressed global KV cache** (`ratio=1`, `head_dim=512`, `qk_rope_head_dim=64`, YaRN `compress_rope_theta=160000`) with zero extra KV cache VRAM, zero extra sparse-indexer FLOPs, and zero extra TP4 PCIe AllReduce traffic.
2. **Score-Ranked `L36_widen8` Sparse-Index Right-Widening (idea by Repne Scasb on Discord):** Standard step-0 Layer-36 top-512 indices suffer index staleness across draft depths `d=1..8`: exact distant source-token recall at `12K` to `23.5K` distance drops from `79.7%` at `d=1` to `56.5%` at `d=6..8`. LocalSpark v4 consumes the `(indices, scores)` already emitted by `b12x` at Layer 36, ranks peaks by score, and right-widens each peak `p` to `[p, p+1, ..., p+7]` strictly below `anchor` up to the fixed `512`-slot budget. Across `177` matched long-copy anchors, `L36_widen8` holds **`91.5%` to `95.5%`** exact distant source-token recall from `d=1` through `d=7` (`89.8%` at `d=8`), exceeding even future-step `Oracle_L36_fut` (`75.1%` to `78.0%`) at `22.8 us/round` on SM120 (`3.1x` cheaper than rejected Anchor-RR `L36+L28` at `70.0 us/round`).
3. **Stage-0 Data-PCA + NoPE Layer-20 Value-Decoder + FP64 Ridge Warm-Start:** Random or zero `o_up` initialization creates a `Q`-`O` optimization saddle where attention probabilities receive unaligned gradients while `W_{o_up} W_{o_down}` cannot decode `layer20_kv` tokens. Stage 0 (`245.64 s` on 1x H100) selects the top-16 backbone Layer-37 copy heads `[35, 30, 47, 7, 55, 10, 52, 31, 49, 17, 13, 22, 53, 23, 19, 16]`, eigendecomposes FP64 `Q^T Q` covariance (`93.22%` variance explained at `q_rank=256`), trains a NoPE-only (`W1[:, -64:] = 0`) rank-256 value decoder `layer20_kv_nope -> token_id` over `4,000,000` cached tokens (`76.23%` val top-1, `83.53%` val top-5), and solves exact FP64 primal ridge regression (`lambda=500`, `4,096` windows / `32,622` tokens) mapping `mtp.1` (`stream_rms=1.4920`) into the Layer-37 query subspace (`train_Q_cos=0.8769`), with `head_gate_init=0.15` and `sink_boost=2.5`.
4. **98%-TV `dpal_tv_kl` Distillation & `1x32` MXFP8 QAT on Virgin `mtp.{1,2}` Shared FFN:** Trained on a strictly decontaminated `T=1.0`-only corpus (`10,192` train sequences / `165,066` est windows, `384` val sequences / `7,100` est windows, `55,459` `T=0` short rows dropped, `0` overlap across all 12 decontamination checks) on Lambda Inc. `8x H100 SXM5`. Replacing pure Forward-KL with D-PAL survival-weighted **`dpal_tv_kl`** (`98%` Total Variation + `2%` Forward-KL, `lk_lambda=0.02`, `beta_base=0.0`) directly optimizes exact `T=1.0` Leviathan acceptance probability, and Stage-1B (`1B_FFN_P1_TV`, `500` steps) applies `1x32` MXFP8 quantization-aware training solely to the 6 downstream shared-FFN weights (`mtp.{1,2}.ffn.shared_experts.{w1,w2,w3}`) plus 14 small non-linear tensors while keeping `mtp.0` and all 1,152 MXFP4 routed experts untouched. Merging into `1x32` MXFP8 folds `head_gate` (`mean=0.9593`) into `mtp.1.global_kv_tap.o_down.weight` for exact 7-tensor Flare compatibility (`mean_rel_fwd_err = 0.00554`, `max_rel_fwd_err = 0.00640`, SHA-256 `9439721108e6b781...`), lifting disjoint Stage-1 validation AL from `3.4799 -> 3.5496` (`+0.0697`) short and `4.9665 -> 5.5668` (`+0.6003`) long.
5. **Recalibrated 8-Node Depth-7 Markov-Fused LiteTree & SM120 Latency-Parity Runtime:** Recalibrated on `67,982` train / `5,823` val / `5,711` held-out test live draft-verify steps generated with `pre_mtp1_ffn` + `L36_widen8` (`8,232,913` parameters, 17 FP32 tensors, `freeze_markov=true`, `freeze_gate0=true`, EMA `0.995`), lifting val AL from `3.2511 -> 3.3414` (`+0.0903`, KL `0.9944 -> 0.6575`, EMA epoch 4) and held-out test AL (`n=5,711`) from `3.0692 -> 3.1667` (`+0.0975`, SE `0.0238`). Packed into Flare's `137`-graph-per-rank SM120 catalog (`548` uploaded graphs, `73` decode Triton PDL graphs/rank, `75.84 GiB/GPU` loaded, `22,112,512` pooled KV tokens, `188.8 GiB` host Engram RAM, `54.8 s` NVMe cold boot) with TP-consensus `b12x` autotuning (`-432 us`), 2-kernel 1-AllGather VP tree verifier (`-180.3 us` at `B=64`), expanded fused `GlobalKVTap` (`M<=64`), `DualBf16TCGemv`, `TILE=128` full-row Markov shortlist, batched 6-layer tree KV commit, and occupancy-guarded Helios cost modeling.

## Mathematical Losslessness Guarantee

LocalSpark v4 modifies zero weights in the 40-layer target model, vision tower, or Engram tables. Every draft tree or linear chain proposed by `mtp.0..2` + `pre_mtp1_ffn` `GlobalKVTap` + Markov-fused LiteTree is evaluated in parallel by unmodified `DeepSeek-V4.1-Flash-1214` inside Flare's packed verification graphs (`W=1..8`) and accepted or resampled via exact multi-rank vocabulary-parallel rejection sampling. By construction, the marginal distribution over emitted tokens at default `temperature=1.0`, `top_p=1.0` is mathematically identical to `DeepSeek-V4.1-Flash-1214`.

## Head-to-Head SM120 Benchmarks: LocalSpark v4 vs v3.1 vs Native DSpark (Hyperflare v0.7.7)

All numbers below were measured live on the exact same four-GPU host (`4x` NVIDIA RTX PRO 6000 Blackwell, `96 GiB` each; GPUs 0 & 2 Max-Q `300 W`, GPUs 1 & 4 Workstation `450 W`, PCIe `RO=1`, Engram in host RAM `188.8 GiB`) on the identical Hyperflare `v0.7.7` serving binary (`--mtp-draft-tokens 7 --mtp-adaptive-verification`, `alpha=1.0`), default sampling (`temperature=1.0`, `top_p=1.0`). Sustained decode throughput (`aggregate_tps`) and 20s sustained measured-window acceptance length (`gen_per_vr`) and raw draft acceptance rate follow the exact `llm-inference-bench v0.9.2` + `scrape_*.json` convention in [`results/deepseek_v41_localspark_v4_benchmarks.json`](results/deepseek_v41_localspark_v4_benchmarks.json).

**Headline live SM120 scorecard (24 valid cells = 19 valid decode cells + 5 held-out suites; `0K C=8` excluded due to `ignore_eos` loop guard):**
- **LocalSpark v4 vs Native DSpark (`alpha=1.0`):** **`20 / 24`** valid cells faster (**`17 / 19`** valid decode cells: `4/4` valid at `0K`, `5/5` at `32K`, `4/5` at `128K`, `4/5` at `256K`; `3/5` held-out with `eval_210 C=60` within `-0.05%`), **`23 / 24`** higher acceptance length (`18/19` decode + `5/5` held-out), and **`21 / 24`** higher depth-1 survival `S_vr(1)` (`16/19` decode + `5/5` held-out).
- **LocalSpark v4 vs LocalSpark v3.1 (`alpha=1.0`):** **`17 / 24`** valid cells faster (`13/19` decode + `4/5` held-out; **`19 / 24`** faster vs `v3.1 alpha_opt` including `16/19` decode) and **`17 / 24`** higher measured-window AL (`12/19` decode + `5/5` held-out).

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

*\*Note on `0K C=8`: `llm-inference-bench` executes open-ended `0K` decode with `ignore_eos=True, max_tokens=8192`. On `localspark_v4`, stream 5 of 8 entered an exact-repetition loop (`\nFavicon`, `515` cycles starting at char `7,142`), triggering the harness loop guard (`aggregate_tps = -3.0`, `aggregate_source = "invalid_exact_repetition"`). That cell is reported as `N/A` and excluded from the `19` valid decode cells (`Prometheus` warmup+window AL was `2.209`). All `19` valid decode cells and all `5` held-out suites had `0` errors and `0` loops.*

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

Cold prefill throughput (`llm-inference-bench v0.9.2`, client wall / GPU prefill / TTFT):

| Prompt Context | Native DSpark | LocalSpark v3.1 | **LocalSpark v4** | v4 vs Native | TTFT (`v4` vs `ND`) |
| --- | ---: | ---: | ---: | ---: | --- |
| `8K` | `47,428` / `50,164` | `47,324` / `49,865` | **`47,527`** / `49,907` | **`+0.21%`** | **`0.172s`** vs `0.173s` |
| `32K` | `60,823` / `62,095` | `60,937` / `62,178` | `59,912` / `61,102` | `-1.50%` | `0.547s` vs `0.539s` |
| `64K` | `62,569` / `63,361` | `62,760` / `63,599` | `62,131` / `62,948` | `-0.70%` | `1.055s` vs `1.047s` |
| `128K` | `63,104` / `63,702` | `63,125` / `63,720` | `62,868` / `63,442` | `-0.37%` | `2.085s` vs `2.077s` |
| `128K` (`prefill_256k` run) | `63,494` / `64,110` | `63,844` / `64,381` | `62,851` / `63,409` | `-1.01%` | `2.085s` vs `2.064s` |

### 3. Held-Out Multi-Domain Suites (`eval_60` & `eval_210`, `T=1.0`, `0` Errors, `0` Loops)

![Held-Out eval_60 and eval_210 Comparison](assets/heldout_eval_comparison.png)

| Suite (6 Stratified Domains) | Native DSpark | LocalSpark v3.1 | **LocalSpark v4** | v4 vs Native | v4 vs v3.1 | Accept Length (`v4` / `v3.1` / `ND`) | Depth-1 `S_vr(1)` (`v4` / `ND`) |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `eval_60 C=1` Cold (`60/60`) | `474.6` | `475.7` | **`482.5`** | **`+7.9` (`+1.66%`)** | **`+6.8` (`+1.43%`)** | **`2.902`** / `2.820` / `2.790` | **`77.6%`** / `74.7%` |
| `eval_60 C=1` Warm (`60/60`) | `501.2` | `484.2` | `487.3` | `-13.9` (`-2.77%`) | **`+3.1` (`+0.64%`)** | **`2.824`** / `2.778` / `2.809` | **`77.0%`** / `74.3%` |
| `eval_60 C=60` (`60/60`) | `2,261.7` | `2,318.4` | **`2,334.8`** | **`+73.1` (`+3.23%`)** | **`+16.4` (`+0.71%`)** | **`2.656`** / `2.553` / `2.522` | **`71.0%`** / `68.2%` |
| `eval_210 C=16` (`210/210`) | `1,531.7` | `1,555.2` | **`1,560.1`** | **`+28.4` (`+1.85%`)** | **`+4.9` (`+0.32%`)** | **`2.597`** / `2.576` / `2.553` | **`70.7%`** / `69.1%` |
| `eval_210 C=60` (`210/210`) | `2,673.6` | `2,691.7` | `2,672.2` | `-1.4` (`-0.05%`) | `-19.5` (`-0.72%`) | **`2.648`** / `2.594` / `2.570` | **`70.9%`** / `69.4%` |

LocalSpark v4 leads **both** Native DSpark and LocalSpark v3.1 in acceptance length on **5 / 5** held-out suites, beats Native on **5 / 5** in depth-1 survival `S_vr(1)`, beats v3.1 in throughput on **4 / 5** suites, and reaches **`2,334.8 tok/s`** (`+73.1 tok/s`, `+3.23%`) on `eval_60 C=60` with zero errors and zero repetition loops.

### 4. SM120 Per-Graph GPU Latency Parity & Kernel Engineering

![SM120 Per-Graph Latency Parity](assets/latency_engineering.png)

Live dominant per-graph GPU latencies (`v0.7.7`, LocalSpark v4 vs v3.1 vs Native DSpark):
- `b1_w8` at `128K C=1`: `5.424 ms` (v4) vs `5.379 ms` (v3.1) vs `5.352 ms` (Native, `+72 us` including `L36_widen8` + `pre_mtp1_ffn` tap).
- `b1_w8` at `256K C=1`: `5.468 ms` (v4) vs `5.405 ms` (v3.1) vs `5.408 ms` (Native, `+60 us` while lifting throughput `+2.96%` vs Native and `+5.18%` vs v3.1).
- `b4_w8` at `0K C=4`: **`9.249 ms`** (v4) vs `9.315 ms` (v3.1) vs `9.306 ms` (Native, **`-57 us` faster than Native**).
- `b32_w8` at `128K C=32`: `24.938 ms` (v4) vs `26.969 ms` (v3.1, **`-2.03 ms` faster than v3.1**) vs `24.230 ms` (Native).
- `b32_w8` at `256K C=32`: **`25.567 ms`** (v4) vs `25.015 ms` (v3.1) vs `26.980 ms` (Native, **`-1.41 ms` faster than Native**).
- `b64_w8` at `0K C=64`: `32.846 ms` (v4) vs `33.955 ms` (v3.1, **`-1.11 ms` faster than v3.1**) vs `32.287 ms` (Native).

### 5. H100 Ablation Ladder, Controlled Placement Lab & Online Long-Copy Evaluation (Lambda Inc. 8x H100 SXM5)

![LocalSpark v4 H100 Ablation Ladder, Placement Lab and LiteTree Recalibration](assets/training_dynamics.png)

All distillation, placement ablations, `scry_probe` evaluations, LiteTree recalibration, and online `eval_long_copy_16` / `eval_60` evaluations ran at exact `T=1.0`, `top_p=1.0`, full `129,280`-vocabulary Leviathan rejection sampling with NVFP4 global-KV serving parity on **8x NVIDIA H100 80GB SXM5** compute donated by **Lambda Inc.**:

1. **Controlled Placement Ablation (Zero-Leakage Fold 1 Unseen `23.5K` Python `b1` & Fold 2 Unseen `13.9K` Legal `b4`, 100% Frozen `mtp.0..2`):**
   - `P2_pre_ffn` (`pre_mtp2_ffn`) achieves `+0.0499 AL` (`95% CI [+0.0102, +0.0996]`) at best step and **`+0.0551 AL` (`[+0.0118, +0.1087]`)** at step 200 on unseen `b1` (`sp17 = 15.1%`, max-head `27.4%`), and `+0.0113` to `+0.0181 AL` on unseen `b4`.
   - `P1_pre_ffn` (`pre_mtp1_ffn`) achieves the highest combined Fold-1 and Fold-2 held-out `val_all` (`+0.0179` to `+0.0193 AL` Fold 1; `+0.0111` to `+0.0129 AL` Fold 2) with zero general-domain penalty (`a4+a6 +0.0000` to `+0.0165 AL`) and `sp17 = 15.5%` (max-head `29.6%`) on `b1`.
   - `P3` (v3.1 `post_mtp2` placement) fails at both `r=256` (`b1 -0.0477`, `a4+a6 -0.074`) and doubled `r=512` (`b1 -0.0322`, `a4+a6 -0.088`), confirming failure stems from lacking a downstream MoE FFN denoiser rather than rank capacity.
2. **380-Anchor `scry_probe` Progressive Ablation (`10` Sequences: `200` On-Policy Subset A + `180` Long-Copy Subset B at `12K` to `23.5K` Back):**

| Model / Ablation Arm | Placement / Index | Overall `AL_d8` (`n=380`) | `AL_d7` | Subset A (`n=200`) | Subset B (`n=180`) | `b1` (`23.5K` Py) | `b4` (`13.9K` Legal) | `sp17` Attn |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Stock 1214 MTP` (untouched base) | `no_tap` | `4.7665` | N/A | `3.2908` | `6.4062` | N/A | N/A | N/A |
| `LocalSpark v3.1` (`L36_step0`) | `post_mtp2` / `step0` | `4.9236` | N/A | `3.3775` | `6.6415` | `7.1464` | `5.4770` | `1.47%` (`b1`) |
| `v3.1 no_tap` (control) | `no_tap` | `4.9331` | `4.7497` | `3.3952` | `6.6419` | `7.1434` | `5.4925` | N/A |
| `1A_P1_C1` (Forward-KL, tap-only) | `pre_mtp1_ffn` / `widen8` | `5.0069` | `4.8094` | `3.4261` | `6.7633` | `7.2925` | `5.6069` | `28.01%` |
| `1A_P2_C1` (Forward-KL, tap-only) | `pre_mtp2_ffn` / `widen8` | `5.0199` | `4.8249` | `3.4555` | `6.7581` | `7.2011` | `5.6543` | `21.05%` |
| `1A_P1_TV` (98%-TV `dpal_tv_kl`, tap-only) | `pre_mtp1_ffn` / `widen8` | `5.0901` | `4.8842` | `3.4866` | `6.8717` | `7.5758` | `5.6359` | `28.63%` |
| `1A_P2_TV` (98%-TV `dpal_tv_kl`, tap-only) | `pre_mtp2_ffn` / `widen8` | `5.0907` | `4.8872` | `3.5096` | `6.8475` | `7.2626` | `5.8025` | `20.41%` |
| `1B_FFN_TV` (`pre_mtp2_ffn` + FFN QAT) | `pre_mtp2_ffn` / `widen8` | `5.1097` | `4.9044` | `3.5257` | `6.8697` | `7.3161` | `5.8390` | `20.14%` |
| `1B_FFN_P1_TV` (unmerged) | `pre_mtp1_ffn` / `widen8` | `5.1159` | `4.9073` | `3.5004` | `6.9109` | `7.6069` | `5.7265` | `27.89%` |
| **`LocalSpark v4` Merged (`1x32` MXFP8)** | **`pre_mtp1_ffn` / `widen8`** | **`5.1154`** | **`4.9068`** | **`3.5018`** | **`6.9083`** | **`7.6072`** | **`5.7173`** | **`27.91%`** |

   - **Exact paired permutation significance (`v4_mtp_merged` vs `v31_notap` across all `10` sequences, `2^10 = 1,024` sign flips):** LocalSpark v4 wins **`8 / 10`** sequences (`+0.1823 AL_d8` anchor-weighted, `+0.1694` sequence-unweighted; exact one-sided **`p = 0.0039`**, two-sided **`p = 0.0078`**; `+0.3489 AL_d8` over untouched Stock 1214). On Subset B (`n=180`), `AL_d8` lifts **`+0.2664`** (`+0.5021` over Stock 1214), `b1` jumps **`+0.4638`** (`7.1434 -> 7.6072`), and copied-span attention jumps **`12.0x`** over LocalSpark v3.1 (`2.32% -> 27.91%`).
3. **H100 Online `eval_long_copy_16` (`16` Unseen `18K` to `41K` Prompts, `T=1.0`, `4/4` Width Wins vs v3.1):**
   - `stage1_V4`: **`3.2301`** vs `3.2198` (`+0.0103`), `stage1_V8`: **`4.6873`** vs `4.5799` (`+0.1074`), `stage1_V16`: **`5.1397`** vs `5.0606` (`+0.0791`), `stage1_dyn_Vstar`: **`4.1740`** vs `3.8492` (**`+0.3248`**, projected SM120 TP4 `643.7` vs `605.0 tok/s`, **`+6.40%`**). On H100 online `eval_60` (`60` prompts), v4 achieves `V4 = 2.5960`, `V8 = 3.3636`, `V16 = 3.6506`, and `dyn_Vstar = 2.8639` (projected `475.94 tok/s`).

### 6. SM120 Quality Verification Scope (`T=1.0`, Honest Status)

![SM120 Lossless Quality and Verification Scope](assets/production_qualification.png)

Verified live on LocalSpark v4 (`gb202-tp4-202612201558`, Hyperflare `v0.7.7`, `0` server errors, `0` inference errors, `0` reasoning truncations):

| Suite | Release Verified | Concurrency | Result | Notes |
| --- | --- | --- | --- | --- |
| LAVD Long-Context Reasoning (`30` trials) | **LocalSpark v4** | `C=30` | **`30 / 30 EXACT`** | `0` fails, `0` truncations, `9,661` avg tok, `133.3` agg / `132.8` req tok/s |
| Estonia Reasoning (`30` trials) | **LocalSpark v4** | `C=30` | **`30 / 30 PASS`** | `0` decoys, `734` avg tok, `109.0` agg / `108.3` req tok/s (`7.0s` avg) |
| Hotel Lights Logic (`30` trials) | **LocalSpark v4** | `C=30` | **`30 / 30 EXACT`** | `0` fails, `0` truncations, `7,530` avg tok, `96.7` agg / `96.6` req tok/s |
| Multimodal Vision & OCR (`1024p`/`2048p`/`C=4`) | **LocalSpark v4** | `C=1` & `C=4` | **`10 / 13 PASS`** | `10/10` non-console images, `0` server errors; `3` misses strictly on tiny Nebius console screenshot (1 transposed char `wv`/`vw`, 1 `l`/`1` glyph, 1 `2048`-tok reasoning cap) |
| Agentic Multi-Turn & Tool-Call (`8` cases) | *Not run on v4* | `C=30` | **Not run on v4** | Prior release v3.1 passed `240 / 240 PASS` (`49.9s`, `0` failures) |
| BFCL v4 7-Category Suite (`T=1.0`) | *Not run on v4* | `C=60` | **Not run on v4** | Prior release v3.1 scored `82.59%` mean (`7/7` vs Stock `81.59%`, `0` errors) |

## Prior Releases (LocalSpark v3.1 & v1)

- **LocalSpark v3.1 (December 19, 2026, signed HF `gb202` commit `2560824a819d728257d1c305cafddc03bb3accbc`):** Used `post_mtp2` `GlobalKVTap` with `L36_step0` indices, `1,500`-step cached FP8 `32x32` LoRA MTP distillation (`768,000` units in `10.4` minutes on Lambda Inc. 8x H100, `val_short_al 3.2328 -> 3.4362`, `val_long_al 5.0211 -> 5.2959`, `o_up` norm `1.4176`), and an 8-node depth-7 Markov-fused LiteTree (`test AL 3.2395 -> 3.3066`). On Hyperflare `v0.7.7` (`alpha=1.0`), v3.1 won `16/25` cells vs Native DSpark (`450.0` `0K C=1`, `3,517.3` `0K C=64`, `2,404.3` `256K C=32`, `2,318.4` `eval_60 C=60`, `2,691.7` `eval_210 C=60`) and passed the full 6-suite release gate (`30/30` LAVD, `30/30` Estonia, `30/30` Hotel Lights, **`240/240 PASS`** Agentic `C=30`, **`82.59%`** BFCL v4 `C=60` beating Stock `81.59%` on `7/7` categories, `12/13` Vision with `8/8` `C=4`). Full v3.1 metrics and its per-batch adaptive `alpha` ablation (`1:0.55,8:1.0,16:1.15,64:1.0`) are preserved under `prior_versions.v3_1` in [`results/benchmarks_summary.json`](results/benchmarks_summary.json) and [`results/training_curves.json`](results/training_curves.json).
- **LocalSpark v1 (December 15, 2026):** Initial release (`post_mtp2` `GlobalKVTap`, `16`-node depth-`8` LiteTree, `135` graphs/rank) archived intact under [`v1/README.md`](v1/README.md).

## Cross-Architecture Validation: Mistral 5 `NemoChonk-Nano-95B` (`SM120 TP2`)

LocalSpark generalizes beyond DeepSeek Sparse-MLA architectures to **Mistral 5** (`mistralai/NemoChonk-Nano-95B-A7B-Preview`, revision `9cd610c3`: `40` fused blocks combining `32` Gated DeltaProduct + `8` NoPE Sparse MQA + `28` Shortcut Latent MoE with `512` MXFP4 routed experts and a `1`-layer Shortcut Latent MoE MTP `mtp_layers.0`). Full technical specification and verified JSON dataset live in [`docs/NEMOCHONK_NANO_95B.md`](docs/NEMOCHONK_NANO_95B.md) and [`results/nemochonk_nano_95b_benchmarks.json`](results/nemochonk_nano_95b_benchmarks.json).

**Status:** `qualified` on single-host SM120 `TP2` (`2x` 96 GiB NVIDIA RTX PRO 6000 Blackwell Workstation, Hyperflare `v0.7.7`, `100%` frozen target backbone); `implemented` for SM120 `TP1`/`TP4`, RoCE `TP`, SM103, and SM121. Training compute (`8x` NVIDIA H100 80GB SXM5) was donated by **Lambda Inc.**

> **Published signed package & upstream PR:** The signed **Mistral 5 NemoChonk-Nano-95B LocalSpark Mode B** Flare `gb202` checkpoint (`gb202-tp2-202612201303`) is published and anonymously verified (empty trust store, `90` companions, stock Hyperflare `v0.7.7` `flare inspect`) at [`brandonmusic/NemoChonk-Nano-95B-LocalSpark-FLARE`](https://huggingface.co/brandonmusic/NemoChonk-Nano-95B-LocalSpark-FLARE) (`gb202` signed commit `7ed1f90e7a110bdff1f699d17108dcec541707d1`, `core_sha256` `5334ea3365c515f4a6fdda2ef958ad60536e6b58d189734696c7b6499c9c9ce1`). Upstream recipe support is open in [`local-inference-lab/hyperflare-recipes#582`](https://github.com/local-inference-lab/hyperflare-recipes/pull/582).

![Mistral 5 NemoChonk-Nano-95B Architecture and Placement Ablation](assets/nemochonk_architecture_and_placement.png)

### Key Technical Results

1. **Shortcut Latent MoE Placement Discovery (`pre_attn` vs `pre_ffn` vs `post_ffn`):** Injecting the `7`-tensor `GlobalKVTap` bridge (`7.01 MiB/rank`, reading Block `22` FP8 block-128 KV at Block `36` top-`2048` DSA indices) immediately after `mtp_linear` and before both `attention_norm` and `shortcut_moe_pre_norm` feeds retrieved long-range context into MTP attention, all `512` routed MXFP4 experts, and the shared MXFP8 expert. On serving-exact held-out evaluation (`eval_60` + `eval_long_30` `16K` to `56K`), `pre_attn` delivers **`5.66x`** the long-context acceptance lift of `post_ffn` (`+0.0419` vs `+0.0074` over trained tap-free control `mode_c_control`), lifting `mode_a_pre_attn` to **`3.1040`** short / **`3.1173`** long `AL d7` at `T=1.0` (`3.1474` / `3.1536` at `min_p=0.005`) and increasing depth-7 survival `S(7)` `4.01x` on short (`1.44% -> 5.78%`) and `2.23x` on long (`2.31% -> 5.15%`).
2. **Local-Window `W=256` Ring MTP (`-17.96%` KV Page VRAM, `+22.15%` Live KV Capacity, `11/11` Speed Sweep):** Replacing paged BF16 MTP KV caches and all `7` draft DSA indexer scans per verification round with a permutation-invariant `256`-token NoPE BF16 continuation ring buffer paired with `pre_attn` `GlobalKVTap` (`mode_b_win256_pre_attn`) cuts speculative KV page size from `411,904 B` to **`337,920 B`** (`-73,984 B/page`, **`-17.96%`**) and expands live SM120 `TP2` KV capacity from `10,207,232` to **`12,468,224` tokens** (**`+22.15%`** vs `stock_d7`; **`+23.39%`** vs `jcartu/WARMIND` `10.10M`). On matched `450 W` `lil-bench standard/1`, `mode_b_d7` outperforms `stock_d7` on **`11/11` cells** (`34,495` vs `32,664 tok/s` 32K prefill `+5.61%`, `30,719` vs `29,133` 128K prefill `+5.44%`, `C1` `407.1 / 426.0 / 426.5` vs `404.7 / 406.3 / 399.4`, `C16` `2,718.2 / 2,456.6 / 2,247.8` vs `2,705.9 / 2,414.5 / 2,210.1`) while cutting per-graph GPU latency by **`59` to `318 us`** across `b1_w2`/`b1_w4`/`b1_w8`/`b8_w2`/`b8_w8`/`b16_w2`/`b16_w8` and leading held-out `eval_60 C=1` at **`453.0 tok/s`** (`+2.07%` vs `stock_d7`).
3. **600 W Throughput, Stacked Open SM120 PRs & 5-Run Tetris Coding-Peak (`T=1.0`):** At `600 W` (`GPU clocks: ok`), unstacked `mode_b_d7` reaches **`35,221 tok/s`** 32K prefill (`0.930s` TTFT, `+10.70%` vs `jcartu/WARMIND` `31,816`) and **`32,512 tok/s`** 128K prefill (`4.031s` TTFT, `+9.01%` vs `29,826`), while `mode_a_d7` reaches **`439.4 tok/s`** at `C1 @ 64K` (`AL 2.061`). Layering `9` open community SM120 PR features (`12` PRs by `aliasocracy`, `lukealonso`, `WynnD`, `kirillbilchenko`, and `fernandaspets`, including bit-exact BF12 `lm_head`, grouped planar-FP8 decode DSA, direct QSA, multi-M MXFP8 split-K, and `triton.enable_pdl`) onto `mode_b_win256_pre_attn` (`mode_b_stacked_d7`, benchmarked pre-release-gate) cuts batched graph time by **`0.48` to `1.25 ms/round`** (`b16_w8` `-1,249 us`, `b8_w4` `-1,193 us`, `b8_w8` `-1,095 us`, `b16_w2` `-869 us`), expands live non-DCP2 KV capacity to **`12,509,184` tokens (`+23.80%` vs `jcartu` `10.10M`)**, reaches **`2,617.5 tok/s`** on `eval_60 C=16`, and **outperforms `jcartu/WARMIND` (`aDTahWJu27W6`, `600 W` `NODE` PCIe) on `7/11` `lil-bench` cells** across the cross-I/O-die PCIe pair: all `3/3` `C16` cells (**`2,968.7` / `2,667.0` / `2,554.0 tok/s`**, up to **`+3.47%`** at `128K`), both long-context `C8` cells (**`1,776.7` / `1,708.1 tok/s`**, **`+2.60%` / `+4.92%`**), and both prefill cells (`35,035` / `32,356 tok/s`, **`+10.12%` / `+8.48%`**), with small-batch `B=1, W>1` adding `+173` to `+533 us/round` from the stacked `flashinfer#610`/`#535` routes. On 5-run Tetris coding-peak at default `T=1.0`, `mode_b_stacked_d7` lifts default thinking to `459.0` median / **`719.2 tok/s`** 1s peak (`+17.5` median / `+121.0` peak over unstacked `mode_b_d7`) and `515.3` median / `749.2` 1s peak (`reasoning_none`); unstacked `mode_b_d7` (`reasoning_none`) reaches `542.5` median / `559.5` best / `758.2` 1s peak, and `mode_a_d7` reaches **`547.5`** median / **`573.0`** best (default thinking) and **`788.2 tok/s`** best 1s peak (`reasoning_none`).
4. **Six-Suite Dual-Overlay Lossless Qualification (`T=1.0`):** Across both `mode_a_pre_attn` and `mode_b_win256_pre_attn`, live serving achieves **`30/30` EXACT** LAVD, **`30/30` PASS** Estonia, **`29/30` EXACT** Hotel Lights (`0` FAIL, `100%` of finished runs), **`128/128` PASS** concurrent `C=16` agentic multi-turn and tool calling (`16/16` tool calls across all `5/5` tool cases), **`80.13%` / `79.61%`** 7-category BFCL v4 at `T=1.0` (`0` inference errors), and **`0` server/inference errors** across `13/13` Pixtral vision and OCR checks (`10/13` exact OCR string matches; `4/4` non-console single-image + `6/8` `C=4`).

![Matched 450 W SM120 TP2 Throughput and Per-Graph Latency](assets/nemochonk_sm120_throughput_and_latency.png)
![600 W SM120 TP2 Comparison and 5-Run Tetris Coding-Peak](assets/nemochonk_600w_and_tetris.png)
![6-Suite Lossless Qualification Gamut](assets/nemochonk_qualification_gamut.png)

## Repository Layout

- `assets/`: Publication-grade 2x retina PNG charts for DeepSeek-V4.1 (`localspark_architecture.png`, `throughput_scaling.png`, `long_context_scaling.png`, `heldout_eval_comparison.png`, `latency_engineering.png`, `training_dynamics.png`, `production_qualification.png`; [`render_charts.py`](assets/render_charts.py)) and Mistral 5 NemoChonk-Nano-95B (`nemochonk_architecture_and_placement.png`, `nemochonk_sm120_throughput_and_latency.png`, `nemochonk_600w_and_tetris.png`, `nemochonk_qualification_gamut.png`; [`render_nemochonk_charts.py`](assets/render_nemochonk_charts.py)).
- `results/`: Machine-readable verified JSON datasets ([`deepseek_v41_localspark_v4_benchmarks.json`](results/deepseek_v41_localspark_v4_benchmarks.json), [`benchmarks_summary.json`](results/benchmarks_summary.json), [`training_curves.json`](results/training_curves.json), [`nemochonk_nano_95b_benchmarks.json`](results/nemochonk_nano_95b_benchmarks.json)).
- `hf_card/`: Published LocalSpark v4 Hugging Face `main` and `gb202` Flare model cards and verbatim [`CREDITS.md`](hf_card/CREDITS.md).
- `docs/`: Generalizable architecture and training recipe for porting `GlobalKVTap` + `L36_widen8` + Stage-0 init + 98%-TV distillation to other models ([`GLOBAL_KV_TAP_RECIPE.md`](docs/GLOBAL_KV_TAP_RECIPE.md)), Mistral 5 `NemoChonk-Nano-95B` cross-architecture specification ([`NEMOCHONK_NANO_95B.md`](docs/NEMOCHONK_NANO_95B.md)), and long-form technical release article ([`twitter_article.md`](docs/twitter_article.md)).
- `training/`: Self-contained model-agnostic `GlobalKVTap` PyTorch reference ([`global_kv_tap_reference.py`](training/global_kv_tap_reference.py)), LocalSpark v4 sanitized training/Stage-0/merge/LiteTree/evaluation pipeline ([`training/v4/`](training/v4/README.md)), and v3.1 training modules.
- `kernels/`: Upstream commit pins, SM120 kernel patches, standalone LocalSpark recipe components, and CUDA unit tests.
- `data/`: Stratified 60-prompt held-out suite (`eval_60_stratified.jsonl`) and corpus recipe (`CORPUS_RECIPE.md`).
- `v1/`: Complete archived December 15, 2026 initial release (`v1/README.md`, `v1/assets/`, `v1/results/`, `v1/hf_card/`).

## Serving the Published Flare Package

Download and serve the signed `gb202` package (`commit 0577c56a3812192b7406df094ea063be3b2735e4`) from [`brandonmusic/DeepSeek-V4.1-Flash-1214-LocalSpark-FLARE`](https://huggingface.co/brandonmusic/DeepSeek-V4.1-Flash-1214-LocalSpark-FLARE) on Hyperflare `v0.7.7` (`--mtp-draft-tokens 7 --mtp-adaptive-verification`, default `alpha=1.0`):

```bash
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

## Credits

- **Compute donation:** **Lambda Inc.** ([`lambda.ai`](https://lambda.ai)) generously donated the **8x NVIDIA H100 80GB SXM5** GPU compute used for corpus feature capture, Stage-0 initialization, Stage-1A/1B online distillation and ablations, `GlobalKVTap` training, Markov-coupled LiteTree recalibration, and online `T=1.0` evaluation.
- **Right-widening index idea:** **Repne Scasb on Discord** proposed right-widening sparse indexer top-k peaks for multi-token suffix coverage, implemented and validated in LocalSpark v4 as score-ranked `L36_widen8` (`91.5%` to `95.5%` exact distant source-token recall across `d=1..7` at `22.8 us/round` on SM120 with zero extra indexer FLOPs).
- **Base models:** DeepSeek-V4.1-Flash-1214 by DeepSeek AI ([`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214), MIT License) and Mistral 5 `NemoChonk-Nano-95B` by Mistral AI ([`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview), Mistral 5 Ecosystem Open-Weight License). Target backbone weights, vision towers, tokenizers, and chat templates originate strictly from these upstream checkpoints and remain 100% frozen in LocalSpark.
- **SoloSpec foundation:** NVIDIA NVLabs SoloSpec ([`NVlabs/SoloSpec`](https://github.com/NVlabs/SoloSpec), MIT License, Hao Guo and collaborators, referenced at commit `054ba23889a14c2757ccd1f12d75d0833759fdb0`). LocalSpark builds on SoloSpec's expected-length speculative training objective and LiteTree branching verification concept, adapting and extending them from dense LoRA self-speculation into a dedicated Multi-Token Prediction (MTP) + `GlobalKVTap` + Markov-coupled tree speculator for sparse MoE models.
- **Serving runtime:** Hyperflare (Flare) `v0.7.7`, [`NVIDIA/hyperflare-inference`](https://github.com/NVIDIA/hyperflare-inference) (Apache-2.0, base commit `e6ec8ebc`), developed by NVIDIA Hyperflare contributors together with Luke Alonso, Martin Vit (`voipmonitor`), Jason Cook, and community contributors. Exact packed verification graph selection, adaptive prefix scoring, occupancy-guarded speculative cost modeling, and multi-rank vocabulary-parallel rejection sampling are provided by Flare.
- **Model recipes, lossless CSF encoding, and release layout:** Local Inference Lab ([`local-inference-lab/hyperflare-recipes`](https://github.com/local-inference-lab/hyperflare-recipes), Apache-2.0, base commit `62f71150`; lossless CSF MXFP4 block-scale encoding `row-base-offset1-u24-exceptions/1`; `llm-inference-bench v0.9.2`; and the multi-branch Flare Hugging Face release layout established in [`local-inference-lab/DeepSeek-V4.1-Flash-1017-FLARE`](https://huggingface.co/local-inference-lab/DeepSeek-V4.1-Flash-1017-FLARE)).
- **SM120 kernels and PCIe TP4 collectives:** `b12x` and FlashInfer by Luke Alonso (`lukealonso`) and Local Inference Lab ([`local-inference-lab/flashinfer`](https://github.com/local-inference-lab/flashinfer), Apache-2.0, base commit `b0e67f2f8`), with Martin Vit (`voipmonitor`) for split-lagged mHC overlapped with PCIe AllReduce, compact prequantized W4A8 MoE kernels, fused RoPE registration, BF16 TC-GEMV split-K and `DualBf16TCGemv` kernels, full-row Markov shortlists, and SM120 PCIe TP4 `RO=1` collective optimizations.
- **Persistent decode megakernel architecture and vocabulary-parallel block-rejection equations:** Fraser Price ([SM120 DeepSeek-V4.1 persistent decoder and vocabulary-parallel sampler](https://huggingface.co/fraserprice/DeepSeek-4.1-Flash-1017-BRRR), Apache-2.0, published October 25, 2026, revision `e23ec13ccbe2`). The SM120 persistent post-attention decode megakernel architecture (`J_WOA` through `J_XF`, 40x128 chunk-pipelined PCIe AllReduce overlap, mHC/Sinkhorn-20 stages, and lock-free route-table coalescing in `src/brrr/kernels/decoder.cu`) was rewritten in CuTe DSL and extended in `b12x` (`local-inference-lab/flashinfer`), and the compact per-rank vocabulary summaries and speculative block-acceptance equations (`src/brrr/vp_sampling.py`) were adapted and extended for Flare's FP32 contract in `local-inference-lab/hyperflare-recipes` (`vocabulary_sampling.py`); both are compiled into the `gb202` package.
- **Training prompt sources:** NVIDIA Nemotron open post-training and cascade prompt collections: [`nvidia/Nemotron-Post-Training-Dataset-v2`](https://huggingface.co/datasets/nvidia/Nemotron-Post-Training-Dataset-v2) (`math`, `code`, `chat`, `stem` splits), [`nvidia/Nemotron-Cascade-2-SFT-Data`](https://huggingface.co/datasets/nvidia/Nemotron-Cascade-2-SFT-Data), and [`nvidia/Nemotron-Cascade-2-RL-data`](https://huggingface.co/datasets/nvidia/Nemotron-Cascade-2-RL-data), subject to each dataset's upstream NVIDIA Open Data / CC-BY license terms. Online target completions were generated directly by DeepSeek-V4.1-Flash-1214.
- **LocalSpark architecture, online distillation recipe, SM120 latency engineering, evaluation, and packaging:** Brandon M. Music (Local Inference Lab). Original contributions include the `GlobalKVTap` zero-VRAM, zero-AllReduce read-only 16-head (`rank=256`) cross-attention bridge into target layer 20's frozen compressed global KV cache; controlled placement ablation establishing upstream pre-FFN (`pre_mtp1_ffn` / `pre_mtp2_ffn`) placement ahead of downstream MoE denoising; Stage-0 Layer-37 copy-head DATA-PCA + 4M-token NoPE Layer-20 value-decoder + FP64 ridge warm-start initialization; score-ranked `L36_widen8` right-widening implementation (building on Repne Scasb's right-widening idea); 98%-TV + 2%-KL `dpal_tv_kl` distillation with `1x32` MXFP8 QAT on virgin `mtp.{1,2}` shared-FFN weights; recalibrated 8-node depth-7 Markov-fused LiteTree; SM120 latency fusions (expanded fused `GlobalKVTap` up to `M<=64`, 2-kernel 1-AllGather vocabulary-parallel tree verifier, fused LiteTree prologue and unpack/confidence epilogue, batched 6-layer tree KV commit, `TILE=128` full-row Markov shortlist, SM120 decode Triton PDL, `FusedRouterTopK` DSMEM cluster split-K with PDL); TP-consensus `b12x` autotune persistence fixing mixed-SKU cache poisoning; Helios execution-occupancy cost guarding; and end-to-end head-to-head evaluation on 4x RTX PRO 6000 Blackwell TP4.
