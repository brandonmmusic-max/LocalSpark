# LocalSpark for Mistral 5 `NemoChonk-Nano-95B`

**Status:** `qualified` on single-host SM120 tensor-parallel-2 (`TP2`) with Hyperflare (Flare) `v0.7.7`; `implemented` (unqualified end-to-end) for single-host SM120 `TP1`/`TP4`, multi-host RoCE tensor parallelism, SM103, and SM121.

**Published signed Flare package:** [`brandonmusic/NemoChonk-Nano-95B-LocalSpark-FLARE`](https://huggingface.co/brandonmusic/NemoChonk-Nano-95B-LocalSpark-FLARE) (`gb202-tp2-202612201303`, `gb202` signed commit `7ed1f90e7a110bdff1f699d17108dcec541707d1`, `core_sha256` `5334ea3365c515f4a6fdda2ef958ad60536e6b58d189734696c7b6499c9c9ce1`, `90` companions anonymously verified against an empty trust store with stock `flare inspect`). Upstream recipe PR: [`local-inference-lab/hyperflare-recipes#582`](https://github.com/local-inference-lab/hyperflare-recipes/pull/582).

**Machine-readable dataset:** [`../results/nemochonk_nano_95b_benchmarks.json`](../results/nemochonk_nano_95b_benchmarks.json)

## 1. System Architecture and Invariants

LocalSpark extends speculative decoding on Mistral AI's hybrid 95B-parameter model (`mistralai/NemoChonk-Nano-95B-A7B-Preview`, revision `9cd610c3`) while keeping all target transformer weights, vision weights, and output logits strictly frozen.

### Target Backbone and Multi-Token Predictor Topology

The base checkpoint (`dim=3072`, `vocab=262,144`, `1,048,576`-token context, default sampling `temperature=1.0`, `top_p=1.0`, `top_k=-1`, `min_p=0.005`) fuses `72` sublayers into `40` wide-residual blocks combining `32` Gated DeltaProduct (`GDP`) mixers and `8` rotary-free (`NoPE`) Sparse Multi-Query Attention (`Sparse MQA`) mixers equipped with FP8 E4M3 block-128 key-value caches and Dynamic Sparse Attention (`DSA`, `4` indexer heads, `topk=2048`). Across those blocks, `28` carry Shortcut Latent Mixture-of-Experts (`MoE`) sublayers (`512` packed MXFP4 routed experts, `10` active per token, `1` MXFP8 shared expert) and `4` carry dense MXFP8 squared-ReLU feed-forward networks.

Speculative drafting runs through a single-layer Shortcut Latent MoE multi-token predictor (`mtp_layers.0`) with an autoregressive recurrent loop supporting up to `7` draft tokens per verification round (`--mtp-draft-tokens 7`). In the unmodified checkpoint, `mtp_layers.0` maintains full paged BF16 key-value caches and a dedicated draft DSA lightning indexer, consuming `73,984 B` per `64`-token page (`17.96%` of each `411,904 B` speculative KV page) and executing one draft DSA scan per speculative step.

### Read-Only Global KV Cross-Attention Bridge (`GlobalKVTap`) and Placement Topology

To give the multi-token predictor direct visibility into long-range target context without allocating additional paged KV cache or executing extra tensor-parallel collectives, LocalSpark attaches a replicated `7`-tensor read-only cross-attention bridge (`mtp_layers.0.global_kv_tap`, `3,673,360` parameters, `7,353,408 B/rank` or `7.01 MiB/rank`, `16` NoPE query heads, rank-`256` query and output bottlenecks, and a learned per-head virtual attention sink):

- **Donor KV source:** Fused Block `22` (`layers.39`, `57.5%` backbone depth), single replicated FP8 E4M3 block-128 NoPE KV head (`head_dim=256`, `528 B/tok`).
- **Donor sparse-index source:** Fused Block `36` (`layers.64`, `92.5%` backbone depth), FP8 DSA lightning indexer emitting request-relative `topk=2048` positions persisted per sequence in continuation storage (`+8,192 B/row`).
- **Injection placement (`pre_attn`):** In Mistral 5's Shortcut Latent MoE block, the `512` routed MXFP4 experts branch on the shortcut residual before `mtp_layers.0.attention`, whereas the MXFP8 shared expert runs after attention. Placing `GlobalKVTap` immediately after `mtp_linear` and before both `attention_norm` and `shortcut_moe_pre_norm` (`pre_attn`) feeds the retrieved global context into `mtp_layers.0.attention`, all `512` routed MXFP4 experts, and the MXFP8 shared expert. Alternative placements inject after attention before the shared expert (`pre_ffn`, bypassing routed experts) or after the combined MoE output directly before `mtp_norm` (`post_ffn`, bypassing all feed-forward capacity).
- **Saddle-breaking initialization (`pre_ffn` and `pre_attn`):** A training-only bottleneck linear decoder trained on `176,128` Block-22 FP8 NoPE value vectors (`4,096` validation tokens, zero held-out overlap, `27.3%` top-1 and `46.7%` top-5 token recovery across `262,144` vocabulary entries) initializes `o_down` and scaled `o_up` (`gain=0.08`) alongside `attn_sink=4.0` and decoupled gradient clipping buckets (`<= 0.5` each).
- **Speculative confidence head:** A `2`-tensor FP32 `Linear(3072, 1)` module (`12 KiB`) attached after `mtp_norm` predicts per-depth acceptance probability `1 - 0.5 * L1(q, p)` for adaptive verification length control.

### Sliding-Window Local Ring MTP (`--mtp-local-window 256`)

In local-window mode (`mode_b_win256_pre_attn`), paged full-context BF16 MTP KV caches and the draft DSA lightning indexer are replaced by a per-request `256`-token BF16 continuation ring buffer paired with rollback-safe per-batch draft scratch (`MAX_LOCAL_DRAFT_DEPTH=8`, `draft_lag=1`). Because `mtp_layers.0` attention is strictly NoPE, linear attention reads across the circular buffer are permutation invariant and preserve atomic prefix-cache snapshot and restore semantics.

Exact memory accounting on `2x` 96 GiB NVIDIA RTX PRO 6000 Blackwell Workstation GPUs (`SM120`, `TP2`, `64`-token logical pages):

| Memory Metric | Stock Depth-7 (`stock_d7`) | Full Sparse + Tap (`mode_a_d7`) | Local-Window `W=256` + Tap (`mode_b_d7`) | Delta (`mode_b_d7` vs `stock_d7`) |
|---|---:|---:|---:|---:|
| Speculative KV page size | `411,904 B` | `411,904 B` | **`337,920 B`** | **`-73,984 B` (`-17.96%`)** |
| Omitted draft DSA indexer weights | `0 B` | `0 B` | **`-2,494,976 B/rank`** | `-2.38 MiB/rank` |
| Added `GlobalKVTap` bridge weights | `0 B` | `+7,353,408 B/rank` | `+7,353,408 B/rank` | `+7.01 MiB/rank` |
| Per-GPU loaded footprint | `32.91 GiB` | `32.96 GiB` | **`32.77 GiB`** | `-0.14 GiB/GPU` |
| Per-GPU KV cache budget | `61.48 GiB` | `61.44 GiB` | **`61.62 GiB`** | `+0.14 GiB/GPU` |
| Live SM120 `TP2` KV pages | `159,488` | `159,360` | **`194,816`** | **`+35,328` pages** |
| Live SM120 `TP2` KV tokens | `10,207,232` | `10,199,040` | **`12,468,224`** | **`+2,260,992` (`+22.15%`)** |

![Mistral 5 NemoChonk-Nano-95B Architecture and Placement Ablation](../assets/nemochonk_architecture_and_placement.png)

## 2. Online Distillation and 8-Arm Serving-Exact Held-Out Ablation

### Conditions and Measurement Protocol

- **Training hardware:** `8x` NVIDIA H100 80GB SXM5 compute donated by Lambda Inc. (`DP=8`, `512` windows/step, `1,500` steps/arm, `L=7` autoregressive unroll, `r=64, alpha=128` `1x32` UE8M0 MXFP8 QAT LoRA on `7` MXFP8 MTP linears, BF16 LoRA on `routed_expert_{down,up}_proj`, trainable MTP RMSNorm scales).
- **On-policy rollout corpus:** `31,605` target-generated prompts sampled at Mistral serving defaults (`T=1.0, top_p=1.0, min_p=0.005`, zero failures): `25,000` short/medium stratified Nemotron prompts, `4,000` multi-turn and function-calling prompts (`ultrachat_200k`, `hermes-function-calling-v1`), and `2,605` long-context prompts (`16K` to `56K` tokens from `LongAlign-10k`, packed `govreport-summarization`, and `SWE-smith-trajectories`), captured across `616` FP8 donor-tap shards (`~131M` tokens).
- **Zero-leakage serving-exact evaluation:** Strictly decontaminated `eval_60` (`60` short/medium sequences, `720` anchors) and `eval_long_30` (`30` sequences `16K` to `56K`, `360` anchors). Every merged `1x32` UE8M0 MXFP8 overlay recomputes committed prefix MTP keys and values across `[0 .. T-2]` before scoring against exact full-vocabulary (`262,144`) FP32 teacher distributions.

### Complete 8-Arm Serving-Exact Held-Out Results

| Arm | MTP KV / DSA | Tap Placement | Short `AL d3` (`T=1.0`) | Short `AL d7` (`T=1.0` / `min_p=0.005`) | Long `AL d3` (`T=1.0`) | Long `AL d7` (`T=1.0` / `min_p=0.005`) | Dual `AL d7` (`T=1.0`) | Long Greedy `d7` | Short / Long `S(7)` | Mean Conf MAE | Overlay SHA-256 (16-char) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `stock_baseline` | Full sparse MQA + DSA | None | 2.5038 | 2.8082 / 2.8439 | 2.5387 | 2.8348 / 2.8648 | 2.8215 | 2.7889 | 1.44% / 2.31% | 0.3529 | stock |
| `mode_c_control` | Full sparse MQA + DSA | None | 2.5718 | 3.0582 / 3.1018 | 2.6249 | 3.0754 / 3.1125 | 3.0668 | 3.0111 | 5.09% / 4.49% | 0.2172 | `c1c86e9c44da458b` |
| `mode_a_additive` | Full sparse MQA + DSA | `post_ffn` | 2.5745 | 3.0746 / 3.1187 | 2.6225 | 3.0828 / 3.1186 | 3.0787 | 3.0083 | 5.40% / 4.92% | 0.2170 | `69f0b180da5ef36c` |
| `mode_a_pre_ffn` | Full sparse MQA + DSA | `pre_ffn` | 2.5734 | 3.0821 / 3.1239 | 2.6202 | 3.0851 / 3.1207 | 3.0836 | 3.0250 | 5.60% / 5.10% | 0.2166 | `2748b431a6c3e0bc` |
| **`mode_a_pre_attn`** | **Full sparse MQA + DSA** | **`pre_attn`** | **2.5801** | **3.1040 / 3.1474** | **2.6358** | **3.1173 / 3.1536** | **3.1107** | **3.0583** | **5.78% / 5.15%** | **0.2155** | `5166cfe23e7b3f03` |
| `mode_b_win256` | `W=256` local ring (no DSA) | `post_ffn` | 2.4606 | 2.8466 / 2.8889 | 2.4418 | 2.7583 / 2.8000 | 2.8025 | 2.7389 | 3.43% / 3.06% | 0.2153 | `09da6167ebf231d6` |
| **`mode_b_win256_pre_attn`** | **`W=256` local ring (no DSA)** | **`pre_attn`** | **2.4970** | **2.9303 / 2.9709** | **2.4797** | **2.8482 / 2.8900** | **2.8892** | **2.8139** | **4.20% / 4.20%** | **0.2162** | `c4064cf8c48dd534` |
| `mode_b_win128` | `W=128` local ring (no DSA) | `post_ffn` | 2.4130 | 2.7580 / 2.8001 | 2.3822 | 2.6625 / 2.7047 | 2.7103 | 2.6139 | 3.07% / 2.73% | 0.2114 | `206a41b41931754e` |

### Ablation Conclusions

1. **Placement effect on Shortcut Latent MoE:** Relative to the tap-free trained control (`mode_c_control`), `post_ffn` adds `+0.0074` long-context `AL d7` (`+0.0119` dual), `pre_ffn` adds `+0.0097` long (`+0.0168` dual), and `pre_attn` adds `+0.0419` long (`5.66x` the long-context lift of `post_ffn`, `+0.0439` dual, `+0.0472` long greedy chain).
2. **Maximum acceptance length (`mode_a_pre_attn`):** Reaches `3.1040` short / `3.1173` long at `T=1.0` (`3.1474` / `3.1536` at `min_p=0.005`), improving over `stock_baseline` depth-3 by `+0.6002` short (`+23.97%`) and `+0.5786` long (`+22.79%`), and raising depth-7 survival `S(7)` by `4.01x` on short context (`1.44% -> 5.78%`) and `2.23x` on long context (`2.31% -> 5.15%`).
3. **Local-window `W=256` viability (`mode_b_win256_pre_attn`):** Moving local-window `W=256` from `post_ffn` to `pre_attn` adds `+0.0899` long `AL d7` (`+0.0867` dual), surpassing `stock_baseline` depth-7 on both short (`2.9303` vs `2.8082`, `+0.1221`) and long (`2.8482` vs `2.8348`, `+0.0134`; `2.8900` vs `2.8648` at `min_p=0.005`) while eliminating paged MTP KV caches and draft DSA indexing.

## 3. Matched 450 W SM120 `TP2` Throughput and Per-Graph Latency

### Conditions

Measured live on identical hardware: `2x` NVIDIA RTX PRO 6000 Blackwell Workstation Edition GPUs (GPUs `1` and `4`, capped at `450 W`), Hyperflare `v0.7.7`, MXFP8 GDP (`--gdp-quantization mxfp8`), MXFP8 draft vocabulary head (`--draft-head-quantization mxfp8`), `--mtp-adaptive-verification`, default sampling (`T=1.0, min_p=0.005`), and `lil-bench standard/1` plus `eval_60` (`60` multi-domain prompts at `C=1` and `C=16`). Zero server errors and zero repetition loops occurred across all four arms.

![Matched 450 W SM120 TP2 Throughput and Per-Graph Latency](../assets/nemochonk_sm120_throughput_and_latency.png)

### `lil-bench standard/1` 4-Arm Matrix (450 W Matched)

| Benchmark Cell | `stock_d3` | `stock_d7` | `mode_a_d7` (Full MQA + Tap) | `mode_b_d7` (`W=256` + Tap) | `mode_b_d7` vs `stock_d7` |
|---|---:|---:|---:|---:|---:|
| Prefill `32K` (`tok/s` / TTFT) | `32,750` (`1.000s`) | `32,664` (`1.003s`) | `32,792` (`0.999s`) | **`34,495`** (`0.950s`) | **`+1,831` (`+5.61%`)** |
| Prefill `128K` (`tok/s` / TTFT) | `29,211` (`4.487s`) | `29,133` (`4.499s`) | `29,267` (`4.478s`) | **`30,719`** (`4.267s`) | **`+1,586` (`+5.44%`)** |
| Decode `C1 @ 0K` (`tok/s`) | `399.3` | `404.7` | `404.2` | **`407.1`** | **`+2.4` (`+0.58%`)** |
| Decode `C1 @ 64K` (`tok/s`) | `417.5` | `406.3` | **`437.8`** (`AL 2.036`) | `426.0` (`AL 1.796`) | **`+19.7` (`+4.86%`)** |
| Decode `C1 @ 128K` (`tok/s`) | `406.0` | `399.4` | `421.4` (`AL 1.906`) | **`426.5`** (`AL 1.797`) | **`+27.0` (`+6.77%`)** |
| Decode `C8 @ 0K` (`tok/s`) | **`1,842.4`** | `1,826.7` | `1,814.1` | `1,834.8` | **`+8.0` (`+0.44%`)** |
| Decode `C8 @ 64K` (`tok/s`) | `1,630.6` | `1,631.1` | `1,618.1` | **`1,631.7`** | **`+0.6` (`+0.04%`)** |
| Decode `C8 @ 128K` (`tok/s`) | `1,456.7` | `1,440.6` | `1,432.7` | **`1,471.0`** | **`+30.3` (`+2.11%`)** |
| Decode `C16 @ 0K` (`tok/s`) | `2,690.3` | `2,705.9` | `2,655.3` | **`2,718.2`** | **`+12.3` (`+0.45%`)** |
| Decode `C16 @ 64K` (`tok/s`) | `2,434.7` | `2,414.5` | **`2,505.9`** (`AL 1.987`) | `2,456.6` | **`+42.1` (`+1.75%`)** |
| Decode `C16 @ 128K` (`tok/s`) | `2,231.5` | `2,210.1` | `2,172.1` | **`2,247.8`** | **`+37.7` (`+1.71%`)** |
| Held-out `eval_60 C=1` (`60/60`) | `442.4` (`AL 1.950`) | `443.8` (`AL 1.972`) | `446.1` (`AL 2.091`) | **`453.0`** (`AL 2.038`) | **`+9.2` (`+2.07%`)** |
| Held-out `eval_60 C=16` (`60/60`) | **`2,519.5`** (`AL 2.298`) | `2,462.1` (`AL 2.242`) | `2,492.8` (`AL 2.333`) | `2,394.9` (`AL 2.210`) | `-67.2` (`-2.73%`) |

### Per-Graph SM120 GPU Latency (`lil-bench`, 450 W)

Removing paged MTP KV attention and all `7` draft DSA indexer scans per verification round lowers per-graph GPU execution time across every dominant `lil-bench` batch/width bucket on `mode_b_d7` relative to `stock_d7`:

| Graph Bucket | `stock_d7` (`ms/graph`) | `mode_a_d7` (`ms/graph`) | `mode_b_d7` (`ms/graph`) | `mode_b_d7` vs `stock_d7` |
|---|---:|---:|---:|---:|
| `b1_w2` | `3.957` | `4.030` (`+73.0 us`) | **`3.898`** | **`-59.2 us`** |
| `b1_w4` | `5.408` | `5.357` (`-50.9 us`) | **`5.090`** | **`-317.9 us`** |
| `b1_w8` | `7.572` | `7.765` (`+193.0 us`) | **`7.420`** | **`-151.9 us`** |
| `b8_w2` | `7.677` | `7.686` (`+9.1 us`) | **`7.497`** | **`-179.3 us`** |
| `b8_w8` | `14.827` | `14.716` (`-110.6 us`) | **`14.661`** | **`-165.9 us`** |
| `b16_w2` | `10.251` | `10.446` (`+194.7 us`) | **`10.005`** | **`-246.1 us`** |
| `b16_w8` | `19.992` | `20.389` (`+397.2 us`) | **`19.717`** | **`-274.9 us`** |

## 4. 600 W SM120 `TP2` Throughput, Open SM120 PR Stack, and 5-Run Tetris Coding-Peak (`T=1.0`)

### Conditions

Measured on `2x` NVIDIA RTX PRO 6000 Blackwell Workstation Edition GPUs (`600 W`, zero clock or thermal throttling, `GPU clocks: ok`), AMD Threadripper PRO 9965WX host (`GPUs 1` and `4` spanning opposite halves of the I/O die), compared against published SM120 `TP2` community receipts: `jcartu/WARMIND-NemoChonk-Nano-95B-DUO-FLARE-gb202` (`lil-bench` receipt `aDTahWJu27W6`, `600 W`, PCIe `NODE` root-port topology) and `eidonix/NemoChonk-Nano-95B-A7B-Preview-FLARE@gb202` (native BF16 GDP + `DCP2` KV sharding, measured at `32K` context and `T=0.0`).

A third 600 W build (`mode_b_stacked_d7`, `gb202-tp2-202612201653`, receipt `aed46a30-764c-49b2-b049-27414a26556e.json.gz`, status: benchmarked pre-release-gate) layers `9` open community SM120 optimization features (`12` open PRs: `local-inference-lab/flashinfer` `#607`, `#610`, `#616`, `#603`, `#535` and `local-inference-lab/hyperflare-recipes` `#552`, `#561`, `#556`, `#514`, `#572`, `#557`, `#543`) plus `--lm-head-quantization bf12` onto `mode_b_win256_pre_attn`. Because `mode_b_stacked_d7` incorporates open unmerged kernel PRs and bit-exact BF12 `lm_head`, it requires separate full release-gate qualification prior to any signed package release.

![600 W SM120 TP2 Comparison and 5-Run Tetris Coding-Peak](../assets/nemochonk_600w_and_tetris.png)

### 600 W `lil-bench` Comparison

| Metric | LocalSpark `mode_b_stacked_d7` (600 W + SM120 PRs) | LocalSpark `mode_b_d7` (600 W) | LocalSpark `mode_a_d7` (600 W) | `jcartu/WARMIND` (`aDTahWJu27W6`, 600 W) | `mode_b_stacked_d7` vs `jcartu` |
|---|---:|---:|---:|---:|---:|
| Live KV Pool | **`12.51M`** (`12,509,184`) | `12.47M` (`12,468,224`) | `10.20M` (`10,199,040`) | `10.10M` (`10,104,448`) | **`+2,404,736` (`+23.80%`)** |
| Prefill `32K` (`tok/s` / TTFT) | **`35,035`** (`0.935s`) | **`35,221`** (`0.930s`) | `34,580` (`0.947s`) | `31,816` (`1.030s`) | **`+3,219` (`+10.12%`)** |
| Prefill `128K` (`tok/s` / TTFT) | **`32,356`** (`4.051s`) | **`32,512`** (`4.031s`) | `31,976` (`4.099s`) | `29,826` (`4.394s`) | **`+2,530` (`+8.48%`)** |
| Decode `C1 @ 0K` (`tok/s`) | `415.6` (`AL 1.663`) | `411.9` (`AL 1.651`) | `400.9` (`AL 1.636`) | `429.3` (`AL 1.643`) | `-13.7` (`-3.20%`) |
| Decode `C1 @ 64K` (`tok/s`) | `394.8` (`AL 1.752`) | `435.2` (`AL 1.850`) | **`439.4`** (`AL 2.061`) | `439.0` (`AL 1.777`) | `-44.1` (`-10.05%`) |
| Decode `C1 @ 128K` (`tok/s`) | `389.4` (`AL 1.914`) | `404.4` (`AL 1.682`) | `431.1` (`AL 2.036`) | `456.3` (`AL 1.939`) | `-66.9` (`-14.67%`) |
| Decode `C8 @ 0K` (`tok/s`) | `1,899.6` (`AL 1.605`) | `1,841.8` (`AL 1.558`) | `1,823.6` (`AL 1.594`) | `1,948.9` (`AL 1.598`) | `-49.3` (`-2.53%`) |
| Decode `C8 @ 64K` (`tok/s`) | **`1,776.7`** (`AL 1.568`) | `1,656.4` (`AL 1.581`) | `1,639.3` (`AL 1.637`) | `1,731.7` (`AL 1.606`) | **`+45.0` (`+2.60%`)** |
| Decode `C8 @ 128K` (`tok/s`) | **`1,708.1`** (`AL 1.639`) | `1,495.2` (`AL 1.617`) | `1,495.6` (`AL 1.690`) | `1,628.0` (`AL 1.945`) | **`+80.1` (`+4.92%`)** |
| Decode `C16 @ 0K` (`tok/s`) | **`2,968.7`** (`AL 1.563`) | `2,739.9` (`AL 1.590`) | `2,672.1` (`AL 1.569`) | `2,955.5` (`AL 1.605`) | **`+13.2` (`+0.45%`)** |
| Decode `C16 @ 64K` (`tok/s`) | **`2,667.0`** (`AL 1.573`) | `2,457.0` (`AL 1.562`) | `N/A*` | `2,636.1` (`AL 1.647`) | **`+30.9` (`+1.17%`)** |
| Decode `C16 @ 128K` (`tok/s`) | **`2,554.0`** (`AL 1.629`) | `2,277.8` (`AL 1.610`) | `2,202.3` (`AL 1.628`) | `2,468.2` (`AL 1.705`) | **`+85.8` (`+3.47%`)** |

*\*`mode_a_d7` at 600 W logged an invalid measurement sentinel (`-3.0`) on `C16 @ 64K`; all remaining 10 cells completed cleanly. External reference: `eidonix/NemoChonk-Nano-95B-A7B-Preview-FLARE@gb202` (native BF16 GDP + `DCP2`, `18.37M` sharded KV, measured at `32K` context and `T=0.0`) records `18,518` / `18,136 tok/s` prefill (`32K` / `128K`) and `288.5` (`C1`), `1,307.1` (`C8`), `1,978.6 tok/s` (`C16`).*

**Interconnect and stacked-kernel attribution:** Even across the Threadripper PRO `9965WX` cross-I/O-die PCIe hop (which adds `0.71 ms/round` relative to `jcartu`'s `NODE` PCIe pair on the matched `stock_d3` control), `mode_b_stacked_d7` outperforms `jcartu`'s `600 W` `aDTahWJu27W6` receipt on **`7/11` `lil-bench` cells** (all `3/3` `C16` cells up to `2,968.7 tok/s`, both long-context `C8` cells at `64K` and `128K`, and both prefill cells) while providing **`+23.80%`** larger non-DCP2 live KV capacity (`12,509,184` vs `10,104,448` tokens, `32.57 GiB/GPU` loaded with BF12 `lm_head`). On held-out `eval_60` (`60/60`, `0` errors, `0` loops), `mode_b_stacked_d7` reaches `454.4 tok/s` (`tau_eff=1.979`) at `C=1` and **`2,617.5 tok/s`** (`tau_eff=2.077`) at `C=16`.

Per-graph GPU latency deltas (`mode_b_stacked_d7` vs unstacked `mode_b_d7` at `600 W`) isolate both the batched speedup and the small-batch trade-off:
- **Batched and single-token-verify wins:** `b1_w1` `-61.2 us` (`3.389` vs `3.450 ms`), `b8_w2` `-480.9 us` (`6.931` vs `7.412 ms`), `b8_w4` **`-1,192.7 us`** (`9.086` vs `10.279 ms`), `b8_w8` **`-1,095.0 us`** (`13.344` vs `14.439 ms`), `b16_w2` **`-869.2 us`** (`9.081` vs `9.950 ms`), and `b16_w8` **`-1,249.3 us`** (`18.104` vs `19.353 ms`).
- **Small-batch speculative trade-off:** `b1_w2` (`+173.4 us`), `b1_w4` (`+365.6 us`), and `b1_w8` (`+533.2 us`) incur small-M dispatch overhead from the stacked `flashinfer#610` / `flashinfer#535` routes, accounting for the `C1 @ 64K / 128K` dip relative to unstacked `mode_b_d7` (`394.8 / 389.4` vs `435.2 / 404.4 tok/s`).

### 5-Run Tetris Browser-Game Coding-Peak (600 W, Default `T=1.0`, `min_p=0.005`, `max_tokens=8192`)

All `30` runs (`3` builds x `2` thinking modes x `5` trials) executed at default sampling with zero server errors. Both median and best sustained rates plus 1-second burst peaks are reported for both thinking configurations:

| Overlay & Thinking Mode | Mean (`tok/s`) | Median (`tok/s`) | Best Run (`tok/s`) | Min Run (`tok/s`) | 1s Peak Mean (`tok/s`) | 1s Peak Median (`tok/s`) | 1s Peak Best (`tok/s`) | Complete (`stop`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `mode_b_stacked_d7` (`default` thinking) | `455.4` | `459.0` | `463.2` | `438.1` | `626.9` | `642.2` | **`719.2`** | `0 / 5` (`8192` cap) |
| `mode_b_stacked_d7` (`reasoning_none`) | `519.0` | `515.3` | `536.1` | `502.1` | `722.2` | `720.3` | **`749.2`** | `2 / 5` |
| `mode_b_d7` (`default` thinking) | `441.7` | `441.6` | `449.4` | `428.1` | `525.9` | `526.1` | `598.2` | `0 / 5` (`8192` cap) |
| **`mode_b_d7` (`reasoning_none`)** | **`526.6`** | **`542.5`** | **`559.5`** | `459.0` | **`742.9`** | **`744.3`** | **`758.2`** | **`3 / 5`** |
| **`mode_a_d7` (`default` thinking)** | **`510.2`** | **`547.5`** | **`573.0`** | `436.7` | `624.7` | `652.1` | `698.1` | `0 / 5` (`8192` cap) |
| `mode_a_d7` (`reasoning_none`) | `508.7` | `525.1` | `538.3` | `475.1` | `742.6` | `736.2` | **`788.2`** | `2 / 5` |

## 5. Six-Suite Lossless Live Serving Qualification (`T=1.0`)

Because target weights are strictly frozen and Hyperflare executes exact multi-rank vocabulary-parallel rejection sampling (`temperature=1.0, top_p=1.0, min_p=0.005`), every emitted token follows the exact target distribution. Both production overlays (`mode_a_pre_attn` on 450 W GPUs `1,4` and `mode_b_win256_pre_attn` on 300 W Max-Q GPUs `0,2`, executed concurrently) completed the full 6-suite qualification gamut:

![6-Suite Lossless Qualification Gamut](../assets/nemochonk_qualification_gamut.png)

| Qualification Suite | Concurrency | `mode_a_pre_attn` (Full Sparse + Tap) | `mode_b_win256_pre_attn` (`W=256` Ring + Tap) | Notes |
|---|---:|---|---|---|
| LAVD Long-Context Consistency (`30` trials) | `C=16` | **`30 / 30 EXACT`** (`0` fail, `0` trunc, `9,456` avg tok) | **`30 / 30 EXACT`** (`0` fail, `0` trunc, `9,506` avg tok) | `100%` exact on both overlays |
| Estonia Reasoning (`30` trials) | `C=16` | **`30 / 30 PASS`** (`0` decoys, `0` fail, `3,168` avg tok) | **`30 / 30 PASS`** (`0` decoys, `0` fail, `2,384` avg tok) | `100%` pass on both overlays |
| Hotel Lights Logic (`30` trials, `32K` cap) | `C=16` | **`29 / 30 EXACT`** (`0` FAIL, `100%` finished, `1` trunc) | **`29 / 30 EXACT`** (`0` FAIL, `100%` finished, `1` trunc) | `0` wrong answers on either overlay |
| Agentic Multi-Turn & Tool-Call (`8` cases) | `C=16` | **`128 / 128 PASS`** (`16/16` tools on `5/5` tool cases, `24.1s`) | **`128 / 128 PASS`** (`16/16` tools on `5/5` tool cases, `31.0s`) | `0` failures, `0` low tool-call cases |
| BFCL v4 7-Category Suite (`T=1.0`) | `C=32` | **`80.13%`** (`0` inference errors, `372s`) | **`79.61%`** (`0` inference errors, `453s`) | `0.52 pp` difference (`T=1.0` variance) |
| Multimodal Pixtral Vision & OCR | `C=1` & `C=4` | **`0` errors (`13/13` OK)** · `10/13` exact OCR (`6/8 C=4` in `2.92s`) | **`0` errors (`13/13` OK)** · `10/13` exact OCR (`6/8 C=4` in `3.31s`) | `4/4` non-console single-image pass; `3` misses are 1-char `l`/`i`/`8` OCR on a low-res console screenshot |

### BFCL v4 Per-Category Accuracy (`C=32`, `T=1.0`, `0` Inference Errors)

| BFCL v4 Category | `mode_a_pre_attn` | `mode_b_win256_pre_attn` | Delta (`B - A`) |
|---|---:|---:|---:|
| `simple_python` | `90.00%` | `89.75%` | `-0.25 pp` |
| `multiple` | `89.50%` | `89.50%` | `+0.00 pp` |
| `parallel` | `87.50%` | `87.00%` | `-0.50 pp` |
| `irrelevance` | `85.42%` | `85.00%` | `-0.42 pp` |
| `live_simple` | `81.01%` | `81.01%` | `+0.00 pp` |
| `parallel_multiple` | `73.50%` | `71.50%` | `-2.00 pp` |
| `multi_turn_base` | `54.00%` | `53.50%` | `-0.50 pp` |
| **7-Category Mean** | **`80.13%`** | **`79.61%`** | **`-0.52 pp`** |

## 6. Software Validation & Scope Boundaries

- **CPU unit and contract suite:** `834` passed (`0` failed) across `tests/cli/`, `tests/mistral5/`, and `tests/recipes/test_replicated_kv_contracts.py`; `84` passed (`0` failed) across `tests/preparation/`. Planning with `--mtp-overlay` imports neither `torch` nor `safetensors`.
- **SM120 CUDA kernel test suite (`tests/mistral5/test_localspark.py`):** `13` passed, `0` failed, `0` skipped covering 1-token prompt parity, ring wrap-around, rollback, CUDA-graph capture with scratch poisoning, provenance isolation, bidirectional scale/dtype validation, contiguity validation, and `speculative4x1`.
- **Real-checkpoint 7-step parity (`NemoChonk-Nano-95B-A7B-Preview`):** Full-sparse `GlobalKVTap` teacher-forced logit cosine `0.99911..0.99672`; local-window `W=256` + `GlobalKVTap` free-running logit cosine `0.99911..0.99872` with `7/7` exact top-1 draft token match.
- **Limitations:** Qualified end-to-end on single-host SM120 `TP2`. Single-host SM120 `TP1`/`TP4`, cross-node RoCE tensor parallelism, SM103, and SM121 are `implemented` and require target-hardware qualification.

## 7. Credits

- **Base model:** Mistral AI (`mistralai/NemoChonk-Nano-95B-A7B-Preview`, revision `9cd610c3`, Mistral 5 Ecosystem Open-Weight License). Target backbone, Pixtral vision tower, tokenizer, and initial MTP weights remain frozen.
- **Training compute donation:** **Lambda Inc.** (`lambda.ai`) donated the `8x` NVIDIA H100 80GB SXM5 compute used for on-policy rollout capture, Block-22 V-decoder warm-start, 8-arm online distillation, and serving-exact evaluation.
- **Speculative training foundation:** NVIDIA NVLabs **SoloSpec** (`NVlabs/SoloSpec`, MIT License) for the expected-length speculative training objective, and **NVIDIA Hyperflare** (`NVIDIA/hyperflare-inference`, Apache-2.0) for the `v0.7.7` runtime, adaptive verification, and vocabulary-parallel exact rejection sampling.
- **Recipes and SM120 kernels:** **Local Inference Lab** (`local-inference-lab/hyperflare-recipes` and `local-inference-lab/flashinfer` / `b12x`, Apache-2.0, including `llm-inference-bench` and `lil-bench`). The stacked `mode_b_stacked_d7` 600 W evaluation incorporates open SM120 optimization PRs authored by **`aliasocracy`** (`flashinfer` `#607`/`#610`/`#616`, `hyperflare-recipes` `#552`/`#561`/`#556`/`#557`/`#543`), **`lukealonso`** (`hyperflare-recipes` `#572`), **`WynnD`** (`hyperflare-recipes` `#514`), **`kirillbilchenko`** (`flashinfer` `#603`), and **`fernandaspets`** (`flashinfer` `#535`).
- **LocalSpark Mistral 5 architecture, placement ablation, local-window ring MTP, SM120 Triton kernels, evaluation, and qualification:** Brandon M. Music (Local Inference Lab).
