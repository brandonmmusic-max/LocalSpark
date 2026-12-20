# GlobalKVTap, Right-Widened Sparse Indexing, and 98%-TV Online Distillation: Architecture Specification and Adaptation Recipe

This specification documents the architecture, placement invariants, sparse-index right-widening mechanism, Stage-0 warm-start initialization, 98%-TV online distillation pipeline, `1x32` MXFP8 quantization-aware training, optional branching tree head, and serving-latency parity checklist for equipping any transformer Multi-Token Prediction (MTP) or speculative draft head with a read-only cross-attention bridge into a frozen global KV cache (**GlobalKVTap**).

The design targets any autoregressive transformer whose speculative draft head cannot directly attend to long-range global KV state: compressed-latent Multi-Head Latent Attention (MLA) models with sparse indexers (such as DeepSeek-V4.1), hybrid sliding-window plus global-attention architectures, Grouped-Query Attention (GQA) or Multi-Query Attention (MQA) models with local or hidden-state-only drafters, and Shortcut Latent MoE models (such as Mistral 5 `NemoChonk-Nano-95B`).

**Implementation and qualification status:**
- **DeepSeek-V4.1-Flash-1214 LocalSpark v4 (Sparse-MLA + `pre_mtp1_ffn` `GlobalKVTap` + `L36_widen8` right-widening + `1x32` MXFP8 QAT + 8-node depth-7 Markov-fused LiteTree on Hyperflare v0.7.7, build `gb202-tp4-202612201558`):** `qualified` on `4x` NVIDIA RTX PRO 6000 Blackwell (`gb202`, SM120, TP4 over PCIe `RO=1`) across the 25-cell throughput/eval sweep (`20/24` valid cells faster vs Native DSpark, `23/24` higher AL), 30x LAVD (`30/30`), 30x Estonia (`30/30`), 30x Hotel Lights (`30/30`), and Vision OCR (`10/13`, `0` server errors; Agentic `C=30` and BFCL v4 `C=60` were not run on v4). Published and anonymously verified (`196` companions, empty trust store) at `brandonmusic/DeepSeek-V4.1-Flash-1214-LocalSpark-FLARE` (`gb202` commit `0577c56a3812192b7406df094ea063be3b2735e4`, `core_sha256` `93e651100c5b759250d8e466af165cbcb2d47708c86ffedea5fe02e89be833a0`). Training compute (`8x NVIDIA H100 80GB SXM5`) was donated by **Lambda Labs**. The `L36_widen8` sparse-index right-widening mechanism implements the idea proposed by **Repne Scasb on Discord**.
- **Mistral 5 `NemoChonk-Nano-95B` (`pre_attn` `GlobalKVTap` + optional `W=256` Ring MTP on Hyperflare v0.7.7):** `qualified` on `2x` SM120 `TP2` (full specification in [`docs/NEMOCHONK_NANO_95B.md`](NEMOCHONK_NANO_95B.md)).
- **Standalone PyTorch reference implementation (`training/global_kv_tap_reference.py`) and sanitized DeepSeek-V4.1 v4 training scripts (`training/v4/`):** `implemented` and syntax/CPU verified; non-qualified target model deployments remain `research-only` until validated end-to-end on the target serving runtime.

---

## 1. The Structural Bottleneck and Four Core Invariants

Speculative decoding accelerates autoregressive generation by proposing a block or tree of draft tokens and verifying them in parallel with the frozen target model. Throughput scales with `E[L] / T_round`, where `E[L]` is the expected number of accepted tokens per verification round and `T_round` is the wall-clock duration of one draft-plus-verify round.

### Why Standard MTP and Draft Heads Hit a Long-Context Wall

Most production speculative draft heads are structurally disconnected from the target model's global KV cache:

1. **Top-layer hidden-state bottlenecks:** MTP layers (such as DeepSeek-V4.1's `mtp.0..2` stack) and external draft heads consume only target hidden states from the top transformer layers at the active decode step (layers `37..39` in DeepSeek-V4.1) together with a short local sliding window (`window_size = 128` in DeepSeek-V4.1).
2. **Compressed or sparse global KV isolation:** Long-context target models store long-range memory in compressed latents (MLA), sparse top-`K` indexed pages (Dynamic Sparse Attention, DSA), or periodic full-attention global layers interleaved between local layers. The draft head has no read path into those pages.
3. **Failure mode past the local window:** Beyond a few hundred tokens (and acutely at `16K` to `256K` context), high-value speculative continuations frequently copy exact identifiers, function signatures, structured schemas, document citations, or earlier reasoning steps. Because those tokens reside outside the draft sliding window, the draft distribution flattens, reducing depth-1 survival `S_vr(1)` and collapsing deeper acceptance `S_vr(2..7)`.

### Core Invariants of GlobalKVTap

LocalSpark resolves this bottleneck under four strict invariants:
1. **Zero base-weight modifications:** All target transformer layers, vision encoders, and auxiliary memory tables remain strictly frozen. Exact rejection sampling guarantees mathematical distributional equivalence at default `temperature=1.0`, `top_p=1.0`.
2. **Zero extra dynamic KV cache VRAM:** The bridge performs read-only cross-attention over an existing target layer's frozen KV cache and never allocates or writes KV slots of its own.
3. **Zero extra sparse-indexer FLOPs:** On models with a sparse indexer, the bridge reuses the committed top-`K` `(indices, scores)` already computed by the target backbone.
4. **Zero extra TP collectives:** Replicating the compact low-rank bridge weights across TP ranks keeps cross-attention rank-local (`13.01 MiB` per rank in DeepSeek-V4.1) with zero added AllReduce traffic.

---

## 2. Architectural Placement: Upstream Pre-FFN Denoising Is Mandatory

Where `GlobalKVTap` injects its residual inside the MTP draft stack determines whether long-range cross-attention translates into held-out acceptance gains or degrades general completions.

### Controlled Placement Evidence (`experiments/globalkvtap_placement_lab_20261219`)

- **Conditions:** Zero-leakage sequence-level cross-validation across `380` anchors (`10` held-out sequences; Fold 1 tests unseen `23.5K`-distance Python `b1` + unseen `a4/a6`; Fold 2 tests unseen `13.9K`-distance legal packet `b4` + unseen `a4/a6`), `100%` frozen `mtp.0..2`, exact `T=1.0` full-`129,280`-vocab Leviathan evaluation, NVFP4 global-KV parity, real 512-slot `L36_widen8` attention, Stage-0 warm-start initialization, Pure Forward-KL (`Suite C1`).
- **Measurements:**
  - **Upstream pre-FFN (`pre_mtp2_ffn` / `P2_pre_ffn`):** Fold 1 unseen `b1` reaches `7.1945` (`+0.0499 AL`, `95% CI [+0.0102, +0.0996]`) at best step and **`7.1997` (`+0.0551 AL`, `[+0.0118, +0.1087]`)** at step 200, with 17-token copied-span attention jumping to `15.1%` (max-head `27.4%`) and single-token exact `p(src+d+1)` at `10` to `12x` uniform across `d=0..5`.
  - **Upstream pre-FFN (`pre_mtp1_ffn` / `P1_pre_ffn`):** Achieves the highest combined held-out `val_all` on both folds (`+0.0179` to `+0.0193 AL` Fold 1; `+0.0111` to `+0.0129 AL` Fold 2) with zero general-domain penalty (`a4+a6 +0.0000` to `+0.0165 AL`) and `sp17 = 15.5%` (max-head `29.6%`) on `b1`. When co-trained with `mtp.{1,2}` shared-FFN `1x32` QAT under `dpal_tv_kl`, `pre_mtp1_ffn` reaches the highest overall 380-anchor `AL_d8 = 5.1154` (`Subset B = 6.9083`, `b1 = 7.6072`, `sp17 = 27.91%`).
  - **Post-FFN (`post_mtp2` / `P3`, used in LocalSpark v3.1):** Fails on every suite, both folds, and both output ranks (`P3_r256`: `b1 -0.0477`, `a4+a6 -0.074`; doubled `P3_r512`: `b1 -0.0322`, `a4+a6 -0.088`, `sp17 = 2.1%–4.9%`).
  - **Pre-`mtp.0` negative control (`P0_pre_mtp0`):** Fails because draft slots `d=1..7` share identical raw mask/noise embeddings before `mtp.0.attn` contextualizes them (`sp17 = 0.5%–2.1%`).
- **Conclusion:** Injecting a 512-slot cross-attention residual directly before the final RMSNorm and `lm_head` (`post_mtp2`) exposes vocabulary logits directly to the ~`70%–90%` background non-target KV mass. Placing `GlobalKVTap` **after contextualizing MTP attention and ahead of downstream nonlinear MoE/FFN refinement** (`pre_mtp1_ffn` in DeepSeek-V4.1, feeding `mtp.1.ffn -> mtp.2.attn -> mtp.2.ffn`; or `pre_attn` in single-layer Shortcut Latent MoE MTP like Mistral 5 `NemoChonk-Nano-95B`) lets downstream MoE experts and subsequent attention denoise distractor mass cleanly.

### Native 4-Lane mHC Injection Invariant

In DeepSeek-V4.1's `hc_mult = 4` manifold hyper-connection draft blocks (`mtp.1` for `pre_mtp1_ffn`), `GlobalKVTap` reads the collapsed pre-FFN stream `c_mid1 = hc_pre(h_mid1, attn_pre1)` (`stream_rms = 1.4920`) and broadcasts the residual uniformly across all 4 lanes:

$$
h_{\text{mid1}}' = h_{\text{mid1}} + \Delta.\text{unsqueeze}(2)
$$

Because the constant vector $[1, 1, 1, 1]^{\top}$ is an exact eigenvector with eigenvalue `1.0` of every doubly-stochastic Sinkhorn mixing matrix, uniform lane injection preserves exact mHC transport and reduces bitwise identically to `no_tap` whenever $\Delta = 0$.

---

## 3. Donor Layer Selection and `L36_widen8` Right-Widening

### 3.1 Donor Global KV Layer (`donor_kv_layer`)

Select one frozen target layer that maintains full-resolution, full-context KV state:
- **Full-context requirement:** Choose a global-attention layer, never a sliding-window local layer.
- **Full temporal resolution (`kv_compress_ratio = 1`):** Select a `ratio = 1` layer so exact token-level identifiers and punctuation remain unblurred (in DeepSeek-V4.1, layer `20` of `40`: `head_dim = 512`, trailing rotary slice `qk_rope_head_dim = 64`, YaRN `compress_rope_theta = 160000`).
- **Mid-to-upper stack semantic placement:** Layers around `45%–65%` of total depth balance lexical copy fidelity with contextual disambiguation.

### 3.2 Eliminating Step-0 Index Staleness with `L36_widen8` Right-Widening

Credit: **Repne Scasb on Discord** proposed right-widening sparse indexer top-k peaks so that a single step-0 retrieval covers multi-token speculative continuations.

#### Why Raw Step-0 Sparse Indices Go Stale Across Draft Depths `d=1..8`

At speculative step `0`, the target backbone's deepest sparse indexer (Layer `36` in DeepSeek-V4.1, `topk = 512`) selects slots relevant to predicting token `anchor`. For multi-token drafting across depths `d = 1..8`, however, the next tokens often copy a contiguous distant span `[src, src+1, ..., src+7]` located `12K` to `256K` tokens back. Layer 36's step-0 top-512 indices frequently capture `src` and `src+1` while omitting `src+4..src+7`.

#### Exact Score-Ranked `L36_widen8` Algorithm

`b12x`'s fused MXFP4 DSA indexer already computes and writes `output_scores` (`[rows, 512]` FP32, position-aligned with `output_indices`) at zero extra indexer FLOPs. `L36_widen8` transforms Layer 36's `(indices, scores)` at `anchor - 1` into a fixed `512`-slot table strictly below `anchor`:

1. Sort the `512` committed candidate indices at `anchor - 1` descending by Layer-36 indexer score.
2. Iterate peaks `p` in descending score order and expand each peak into the contiguous right-widened window `[p, p+1, ..., p+7]` (`widen_width = 8`), clamping strictly to the causal prefix bound `0 <= idx < floor(anchor / kv_compress_ratio)`.
3. Deduplicate in priority order and truncate at exactly `512` slots (zero increase in KV slots attended, zero increase in KV VRAM).

#### Verified Retrieval and SM120 Latency Evidence (`experiments/scry_index_probe_20261219`)

Across `177` matched long-context copy anchors (`12.0K` to `23.5K` token copy distance, capped strictly at `512` slots):

| Policy (512-Slot Budget) | `d=0` | `d=1` | `d=2` | `d=3` | `d=4` | `d=5` | `d=6` | `d=7` | `d=8` | SM120 Cost (`B=1..32`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `L36_step0` (v3.1 baseline) | `77.4%` | `79.7%` | `71.8%` | `71.8%` | `67.8%` | `57.6%` | `56.5%` | `57.6%` | `56.5%` | `0.0 us` |
| `L36_widen3` (`[p..p+2]`) | `89.8%` | `92.7%` | `96.6%` | `93.8%` | `88.7%` | `81.9%` | `77.4%` | `70.1%` | `66.7%` | `22.8 us` |
| **`L36_widen8` (`[p..p+7]`, v4)** | **`85.3%`** | **`91.5%`** | **`94.4%`** | **`94.9%`** | **`94.9%`** | **`94.9%`** | **`94.9%`** | **`95.5%`** | **`89.8%`** | **`22.8 us`** |
| `Oracle_L36_fut` (future L36 at `a+d`) | `75.1%` | `78.0%` | `76.3%` | `77.4%` | `78.0%` | `76.3%` | `75.1%` | `75.1%` | `75.1%` | Oracle |
| `RR_L36_L28` (rejected Anchor-RR) | `76.8%` | `78.5%` | `71.8%` | `71.2%` | `68.9%` | `58.8%` | `53.7%` | `57.6%` | `53.7%` | `70.0 us` |

- `L36_widen8` holds `91.5%–95.5%` recall across `d=1..7`, outperforming even future-step `Oracle_L36_fut` at `22.8 us/round` (~`0.3%` of a verify round).
- Cross-layer Anchor-RR (`L36 + L28/L24`) degrades recall while costing `3.1x` more (`70.0 us/round`) and extra per-layer state; do not use Anchor-RR on DeepSeek-V4.1.
- On dense global-attention architectures without a sparse indexer, use the deterministic zero-compute selector (`sink + strided + recent` capped at `K_sel = 256..512`, implemented in `training/global_kv_tap_reference.py`).

---

## 4. Exact Read-Only Low-Rank Cross-Attention Formulation & 7-Tensor Schema

Let $x \in \mathbb{R}^{B \times M \times D}$ be the collapsed pre-FFN draft stream (`c_mid1` in `mtp.1` for DeepSeek-V4.1 v4), with per-row token positions $p \in \mathbb{Z}^{B \times M}$ and live mask $\ell_{b,m} = \mathbb{I}[p_{b,m} \ge 0]$. Let the frozen donor KV slice consist of `K_sel = 512` gathered slots with boolean validity mask $v \in \{0, 1\}^{B \times K_{\text{sel}}}$:

1. **Input RMSNorm (masked on inactive rows):** $\hat{x} = \text{RMSNorm}(x;\, w_{\text{in}}, \epsilon) \odot \ell$.
2. **Low-rank query bottleneck:** $q_{\text{low}} = \text{RMSNorm}(\hat{x} W_{q,\text{down}}^{\top};\, w_{q,\text{norm}}, \epsilon)$, $Q = \text{reshape}(q_{\text{low}} W_{q,\text{up}}^{\top},\; [B, M, H_{\text{tap}}, d_k])$.
3. **Donor-matched RoPE / YaRN alignment:** Apply rotary embedding using the donor KV layer's exact frequency table at query positions $\max(p, 0)$ to the trailing rotary channels `Q[..., -d_rope:]` (skip if donor layer is NoPE).
4. **Read-only cross-attention with learnable FP32 per-head attention sink $s_h$:**
   $$
   S_{b,m,h,k} = d_k^{-1/2} \langle \tilde{Q}_{b,m,h},\, K_{b,k,g(h)} \rangle, \qquad P_{b,m,h,k} = \frac{\exp(S_{b,m,h,k})}{\exp(s_h) + \sum_{k'=1}^{K_{\text{sel}}} \exp(S_{b,m,h,k'})}, \qquad O_{b,m,h} = \sum_{k=1}^{K_{\text{sel}}} P_{b,m,h,k} V_{b,k,g(h)}
   $$
   Preserve `attn_sink` strictly in `FP32` to prevent BF16 exponent quantization from distorting abstention mass and to keep softmax NaN-free on empty prefixes.
5. **Conditional inverse RoPE on attended output:** For shared compressed-latent caches ($K = V = C$ with rotated trailing `d_rope` channels), apply $\tilde{O} = \text{RoPE}^{-1}(O,\, p;\, \theta_{\text{donor}},\, \text{YaRN})$. For separate unrotated-`V` caches (GQA/MQA/decoupled MLA), set $\tilde{O} = O$.
6. **Low-rank residual projection:** $o_{\text{low}} = \text{flatten}(\tilde{O}) W_{o,\text{down}}^{\top}$, $\Delta = (o_{\text{low}} W_{o,\text{up}}^{\top}) \odot \ell$.

During training, an optional per-head scalar `head_gate` (`[H_tap]`, initialized at `0.15`) scales each head's attended output before `o_down`. At merge time (`training/v4/merge_stage1_mtp.py`), `head_gate` is folded algebraically into the corresponding head columns of `o_down.weight`, preserving the exact **7-tensor serving schema** (`13.01 MiB/rank` in DeepSeek-V4.1: `in_norm.weight`, `q_down.weight`, `q_norm.weight`, `q_up.weight`, `attn_sink` FP32, `o_down.weight`, `o_up.weight`).

---

## 5. Breaking the `Q`-`O` Optimization Saddle: Stage-0 Warm-Start Initialization

### Why Zero-Init `o_up = 0` or Random Init Stalls GlobalKVTap

In `GlobalKVTap`, the gradient flowing back into attention probabilities is:

$$
\frac{\partial \mathcal{L}}{\partial P_{b,m,h,k}} = \left\langle \frac{\partial \mathcal{L}}{\partial \Delta_{b,m}},\; W_{o,\text{up}} W_{o,\text{down}}^{(h)} V_{b,k} \right\rangle
$$

When `o_up` is zero-initialized or `W_{o_up} W_{o_down}` is random, attention queries receive unaligned noise gradients: `Q` cannot learn to attend to distant target tokens `src + d + 1` until `O` can decode `layer20_kv` tokens into vocabulary-aligned hidden vectors, while `O` cannot learn a `512 -> 129,280` decoder from diffuse background attention. Under v3.1's `o_up = 0` recipe, `GlobalKVTap` stayed at `2.32%` copied-span attention (below uniform `3.32%`).

### Three-Step Stage-0 Warm-Start (`training/v4/stage0_init_globalkvtap_v4.py`)

Stage 0 eliminates the saddle completely in **`245.64 s`** on a single H100 using only training-corpus teacher captures (zero validation leakage):

1. **Layer-37 Copy-Head DATA-PCA (`q_up` basis):** Identify the top-16 backbone Layer-37 copy heads (`[35, 30, 47, 7, 55, 10, 52, 31, 49, 17, 13, 22, 53, 23, 19, 16]` on DeepSeek-V4.1; never select from final Layer 39, where copy heads have already fired). Accumulate FP64 query covariance `Q^T Q` on training captures and eigendecompose into orthonormal `U_q` (`[8192, 256]`), explaining **`93.22%`** of query variance (`cov_tgt_rms = 8.5655`).
2. **4M-Token NoPE Value Decoder (`o_down`, `o_up` basis):** Train a rank-`256` linear bottleneck `layer20_kv_nope -> token_id` (`W1[:, -64:] = 0` every step so rotary channels are masked out) against frozen `mtp[-1].norm -> lm_head` over `4,000,000` cached `(layer20_kv, token_id)` pairs (`3,983,616` train / `16,384` val, `2,000` steps, `224.53 s`). On DeepSeek-V4.1, this reaches **`76.23%` val top-1** and **`83.53%` val top-5** (`val_ce = 1.4383`), immediately giving step-1 attention gradients an accurate `layer20_kv -> vocabulary` readout.
3. **FP64 Primal Ridge Alignment (`q_down` mapping):** Run frozen `mtp.0..2` on `4,096` stratified training windows (`32,622` tokens) to extract the `pre_mtp1_ffn` (and `pre_mtp2_ffn`) streams and solve exact FP64 primal ridge regression (`lambda = 500.0`, `8.78 s`) mapping the MTP stream into `Q_37 @ U_q`, achieving **`train_Q_cos = 0.8769`** (`pre_mtp1_ffn`) and `0.8776` (`pre_mtp2_ffn`). Scale `q_up = U_q * tgt_rms`, `o_down = W1 / 16` across heads, `o_up = W2 * (stream_rms / dec_rms)`, `head_gate = 0.15`, and `attn_sink = L37_sink_sel + 2.5`.

---

## 6. Decontaminated `T=1.0` Corpus, 98%-TV `dpal_tv_kl` Distillation, and `1x32` MXFP8 QAT

### 6.1 Strictly Decontaminated `T=1.0` Surgical Corpus (`training/v4/build_v4_surgical_corpus.py`)

- **Mandatory `T=1.0`-only rule:** Drop every `T=0` completion (`55,459` `T=0` short rows dropped in LocalSpark v4). Train exclusively on on-policy `temperature = 1.0`, `top_p = 1.0` rollouts from the frozen target model.
- **Balanced short + long-copy stratification:** LocalSpark v4 selects `10,192` training sequences (`165,066` estimated windows: `8,192` `<4K`, `768` `4K–8K`, `480` `8K–16K`, `512` `16K–32K`, `192` `32K–48K`, `48` `48K–64K`), `384` disjoint validation sequences (`7,100` estimated windows), and `16` held-out `eval_long_copy_16` sequences (`18,443` to `40,918` tokens, `100%` with `>= 10%` distant copy density).
- **Zero-overlap verification:** Assert `0` source-ID and `0` prompt-hash overlaps across all 12 pairwise checks against `train`, `val`, `eval_long_copy_16`, `eval_60`, `eval_210`, and the `380`-anchor `scry_probe` suite.

### 6.2 D-PAL Survival-Weighted 98%-TV `dpal_tv_kl` Objective (`training/v4/dsv41_core.py`)

Under exact speculative rejection sampling at `T=1.0`, per-position acceptance probability is the exact full-vocabulary overlap $\alpha_k = \sum_{v \in \mathcal{V}} \min(p_k(v), q_k(v)) = 1 - \text{TV}(p_k, q_k)$. Pure Forward-KL over-penalizes low-probability tail tokens that have negligible effect on rejection acceptance. LocalSpark v4 optimizes **`dpal_tv_kl`** across all valid block depths $k \in \{0, \dots, 7\}$ with serving-parity NVFP4 global-KV quantizers enabled:

$$
d_k = \lambda \, D_{\text{KL}}(p_k \,\|\, q_k) + (1 - \lambda)\,\text{TV}(p_k, q_k), \qquad \lambda = 0.02 \;\; (98\%\text{ TV} + 2\%\text{ Forward-KL})
$$

Weighted by stop-gradient normalized **D-PAL survival weights** $w_k \propto P_k T_k$, where prefix survival $P_k = \prod_{j < k} \alpha_j$ and division-free backward tail expectation $T_k = 1 + \text{valid}_{k+1} \cdot \alpha_{k+1} \cdot T_{k+1}$, plus unconditional confidence BCE (`lambda_conf = 0.5`), MoE router KL (`router_kl_weight = 0.02`), and `beta_base = 0.0`.

Switching from Forward-KL to 98%-TV `dpal_tv_kl` alone lifts 380-anchor `scry_probe` `AL_d8` by **`+0.0832 AL`** on `pre_mtp1_ffn` (`1A_P1_C1: 5.0069 -> 1A_P1_TV: 5.0901`) and **`+0.0708 AL`** on `pre_mtp2_ffn` (`1A_P2_C1: 5.0199 -> 1A_P2_TV: 5.0907`) with `100%` frozen MTP weights.

### 6.3 Surgical Stage-1B `1x32` MXFP8 QAT on Virgin Downstream Shared FFN

Stage-1B (`1B_FFN_P1_TV`, `500` steps on Lambda Labs `8x H100 SXM5`) co-trains `mtp.1.global_kv_tap` jointly with only the `6` downstream shared-FFN weights (`mtp.{1,2}.ffn.shared_experts.{w1,w2,w3}`) via `FullParamMXFP8Linear` using native **`1x32` row-wise MXFP8 QAT STE** plus `14` small non-linear tensors (norms, mHC scales/bases, MoE gates, Markov and confidence heads), keeping `mtp.0` and all `1,152` MXFP4 routed experts untouched.

- **Merge parity (`training/v4/merge_stage1_mtp.py`):** Folding `head_gate` (`mean = 0.9593`) into `o_down.weight` and quantizing the `6` shared-FFN weights to `1x32` MXFP8 yields `mean_rel_fwd_err = 0.00554` (`max = 0.00640`), losing only `0.0005 AL` across `380` anchors (`5.1159 -> 5.1154`, SHA-256 `9439721108e6b781...`).
- **Qualified H100 evidence (`results/deepseek_v41_localspark_v4_benchmarks.json`):**
  - Disjoint Stage-1 validation: short AL `3.4799 -> 3.5496` (`+0.0697`), long AL `4.9665 -> 5.5668` (`+0.6003`).
  - 380-anchor `scry_probe` (`T=1.0` full-vocab): **`5.1154`** vs `v31_notap 4.9331` (**`+0.1823 AL`**, `8/10` sequences won, exact `2^10` paired permutation one-sided `p = 0.0039` / two-sided `p = 0.0078`; **`+0.3489 AL`** over Stock 1214 `4.7665`); Subset B **`6.9083`** (`+0.2664`, `b1 = 7.6072` `+0.4638`, `sp17 = 27.91%`, **`12.0x`** v3.1).
  - Online `eval_long_copy_16` (`16` unseen `18K–41K` prompts, `T=1.0`): wins **`4 / 4`** tree widths vs v3.1 (`V4: 3.2301` vs `3.2198`, `V8: 4.6873` vs `4.5799`, `V16: 5.1397` vs `5.0606`, `dyn_V*: 4.1740` vs `3.8492` `+0.3248`).

---

## 7. Markov-Coupled Branching Tree Head (LiteTree v4 Recalibration)

Recalibrate the 8-node depth-7 Markov-fused LiteTree head (`8,232,913` parameters, 17 FP32 tensors, `training/v4/train_litetree_hybrid.py`) on live draft-verify steps recorded with the merged v4 drafter (`pre_mtp1_ffn` + `L36_widen8`), freezing the Markov sidecar (`freeze_markov = true`, `freeze_gate0 = true`) and applying EMA `0.995` + SWA:
- **DeepSeek-V4.1 v4 verified evidence (Lambda Labs `8x H100`):** `67,982` train / `5,823` val / `5,711` held-out test steps; val AL lifts from `3.2511` (stock) to **`3.3414`** (`+0.0903`, EMA epoch 4, KL `0.9944 -> 0.6575`); held-out test AL (`n = 5,711`) lifts from `3.0692` to **`3.1667`** (**`+0.0975`**, SE `0.0238`, KL `0.7431`).

---

## 8. Serving and SM120 Latency-Parity Checklist

Higher acceptance length yields net wall-clock speedup only when speculative overhead per round stays well below saved verification time:

1. **Fuse `GlobalKVTap` (`M <= 64`) and overlap slot translation:** Fuse residual collapse + `in_norm`, overlap index-to-physical-slot mapping behind `q_down`/`q_norm`/`q_up+RoPE`, read packed quantized donor KV pages directly, and fuse `o_up + residual add` into downstream normalization (`-25.1 us` at `B = 8`).
2. **Keep `L36_widen8` score-sort under `25 us/round`:** Reuse `b12x`'s existing `output_scores` with zero extra indexer FLOPs (`22.8 us/round` on SM120 across `B = 1..32`).
3. **Collapse vocabulary-parallel verification to 2 kernels and 1 `AllGather`:** `-4.9 us` at `B = 1` and `-180.3 us` at `B = 64` with `9.5e-7` numerical parity.
4. **Enforce TP-consensus `b12x` autotuning on heterogeneous GPUs (`flashinfer` `b617513ae`):** Eliminates mixed-SKU split-K cache poisoning, recovering `-432 us/graph` on `B = 1` tree verification.
5. **Guard the speculative scheduler cost model by active occupancy (`hyperflare-inference` `c8566a6c`):** Reduces under-filled `b4_w8` leakage on `eval_60 C=1` from `1,076` rounds to `4` rounds.
6. **Verify live SM120 parity at default `T = 1.0, top_p = 1.0` (`alpha = 1.0`):** On identical Hyperflare `v0.7.7` hardware and binary, LocalSpark v4 wins **`20 / 24`** valid cells vs Native DSpark (`17/19` valid decode + `3/5` held-out; `23/24` higher AL, `21/24` higher `S_vr(1)`), reaches `3,578.0 tok/s` at `0K C=64`, `453.3 tok/s` at `256K C=1` (`+5.18%` vs v3.1, `+2.96%` vs Native), `2,426.0 tok/s` at `256K C=32` (`-1.41 ms/graph` faster), and `2,334.8 tok/s` (`+73.1`) on `eval_60 C=60`.

---

## Credits and Reference Files

- **Compute donation:** **Lambda Labs** (`lambda.ai`) donated the `8x NVIDIA H100 80GB SXM5` GPU compute used for corpus capture, Stage-0 warm-start, Stage-1A/1B distillation and ablations, LiteTree v4 recalibration, and online `T=1.0` evaluation.
- **Right-widening index idea:** **Repne Scasb on Discord** proposed right-widening sparse indexer top-k peaks for multi-token suffix coverage (`L36_widen8`).
- **Standalone PyTorch reference:** [`training/global_kv_tap_reference.py`](../training/global_kv_tap_reference.py)
- **Sanitized LocalSpark v4 pipeline:** [`training/v4/README.md`](../training/v4/README.md) (`build_v4_surgical_corpus.py`, `stage0_init_globalkvtap_v4.py`, `dsv41_core.py`, `fp4_fp8_frozen_autograd.py`, `train_stage1_solodspark.py`, `eval_scry_probe_v4.py`, `merge_stage1_mtp.py`, `train_litetree_hybrid.py`, `eval_localspark_al.py`, `run_localspark_v4_pipeline.sh`)
- **Verified JSON datasets and credits:** [`results/deepseek_v41_localspark_v4_benchmarks.json`](../results/deepseek_v41_localspark_v4_benchmarks.json), [`results/benchmarks_summary.json`](../results/benchmarks_summary.json), [`CREDITS.md`](../CREDITS.md)
