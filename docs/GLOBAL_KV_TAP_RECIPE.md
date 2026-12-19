# GlobalKVTap and Dual-Context Online Distillation: Architecture Specification and Adaptation Recipe

This specification documents the architecture, mathematical formulation, dual-context online distillation pipeline, optional branching tree head, and serving-latency parity checklist for equipping any transformer Multi-Token Prediction (MTP) or speculative draft head with a read-only cross-attention bridge into a frozen global KV cache (**GlobalKVTap**).

The design targets any autoregressive transformer whose speculative draft head cannot directly attend to long-range global KV state: compressed-latent Multi-Head Latent Attention (MLA) models with sparse indexers (such as DeepSeek-V4.1), hybrid sliding-window plus global-attention architectures, Grouped-Query Attention (GQA) or Multi-Query Attention (MQA) models with local or hidden-state-only drafters, and external draft heads fed solely by top-layer target hidden states.

**Implementation and qualification status:**
- **DeepSeek-V4.1-Flash-1214 (Sparse-MLA + `mtp.2` GlobalKVTap + 8-node depth-7 Markov-fused LiteTree on Hyperflare v0.7.7):** `qualified` on 4x NVIDIA RTX PRO 6000 Blackwell (`gb202`, SM120, TP4 over PCIe `RO=1`), trained on `8x NVIDIA H100 80GB SXM5` compute donated by **Lambda Labs**. Published and anonymously verified at `brandonmusic/DeepSeek-V4.1-Flash-1214-LocalSpark-FLARE` (`gb202` commit `2560824a819d728257d1c305cafddc03bb3accbc`).
- **Standalone PyTorch reference implementation (`training/global_kv_tap_reference.py`):** `implemented` and CPU self-tested for both compressed-latent MLA (`K=V` with inverse output RoPE) and standard separate-`K/V` GQA/MQA modes, with sparse index gather and index-free fallback selection; non-DeepSeek target model deployments are `research-only` until validated end-to-end on the target serving runtime.

---

## 1. The Structural Bottleneck

Speculative decoding accelerates autoregressive generation by proposing a block or tree of draft tokens and verifying them in parallel with the frozen target model. Throughput scales with `E[L] / T_round`, where `E[L]` is the expected number of accepted tokens per verification round and `T_round` is the wall-clock duration of one draft-plus-verify round.

### Why Standard MTP and Draft Heads Hit a Long-Context Wall

Most production speculative draft heads are structurally disconnected from the target model's global KV cache:

1. **Top-layer hidden-state bottlenecks:** MTP layers (such as DeepSeek-V4.1's `mtp.0..2` stack) and external draft heads (EAGLE or Medusa variants) consume only target hidden states from the top transformer layers at the active decode step (layers `37..39` in DeepSeek-V4.1) together with a short local sliding window (`window_size = 128` in DeepSeek-V4.1).
2. **Compressed or sparse global KV isolation:** Long-context target models store long-range memory in compressed latents (MLA), sparse top-`K` indexed pages (Dynamic Sparse Attention, DSA), or periodic full-attention global layers interleaved between local sliding-window layers. The draft head has no read path into those pages.
3. **Failure mode past the local window:** Beyond a few hundred tokens (and acutely at `16K` to `256K` context), high-value speculative continuations frequently copy exact identifiers, function signatures, structured schemas, document citations, or earlier reasoning steps. Because those tokens reside outside the draft sliding window, the draft distribution flattens, reducing depth-1 survival `S_vr(1)` and collapsing deeper acceptance `S_vr(2..7)`.

### Why Naive Fixes Degrade Decode Latency or Capacity

- **Allocating a dedicated draft global KV cache:** Storing separate global KV pages for the draft stack reduces total pooled KV capacity per GPU and adds global KV write/commit bandwidth on every decode round. On 4x 96 GiB Blackwell GPUs running DeepSeek-V4.1, Hyperflare pools `22,174,208` KV tokens at `75.27 GiB/GPU`; duplicating global KV pages would directly tax serving concurrency.
- **Running an independent sparse indexer in the draft head:** Re-scoring full prefix history inside the drafter adds `O(L)` compute and memory traffic per speculative step, eroding single-stream latency.
- **Tensor-parallel sharding of draft cross-attention:** Adding a new column/row-parallel projection inside the draft layer introduces an extra inter-GPU AllReduce collective per draft pass. On PCIe TP4 (`RO=1`), even one extra AllReduce costs tens of microseconds per round and cancels modest gains in acceptance length.

### Core Invariants of GlobalKVTap

LocalSpark resolves this bottleneck under four strict invariants:
1. **Zero base-weight modifications:** All target transformer layers, vision encoders, and auxiliary memory tables remain strictly frozen. Exact rejection sampling guarantees mathematical distributional equivalence at default `temperature=1.0`, `top_p=1.0`.
2. **Zero extra dynamic KV cache VRAM:** The bridge performs read-only cross-attention over an existing target layer's frozen KV cache and never allocates or writes KV slots of its own.
3. **Zero extra sparse-indexer compute:** On models with a sparse indexer, the bridge reuses the committed top-`K` indices already computed by the target backbone.
4. **Zero extra TP collectives:** Replicating the compact low-rank bridge weights across TP ranks keeps cross-attention rank-local (`13.01 MiB` per rank in DeepSeek-V4.1) with zero added AllReduce traffic.

---

## 2. Generalizing GlobalKVTap to Any Target Architecture

The reference implementation in [`training/global_kv_tap_reference.py`](../training/global_kv_tap_reference.py) (`GlobalKVTapConfig`, `GlobalKVTapBridge`) and the production DeepSeek-V4.1 modules in [`training/dsv41_core.py`](../training/dsv41_core.py) (`GlobalKVTap`) and [`kernels/hyperflare_recipes/recipes/deepseek41/solospec_weights.py`](../kernels/hyperflare_recipes/recipes/deepseek41/solospec_weights.py) (`GlobalKVTapWeights`) share the same 7-tensor interface.

### 2.1 Selecting the Donor Global KV Layer and Donor Index Layer

#### Donor Global KV Layer (`donor_kv_layer`)

Select one frozen target layer that maintains full-resolution, full-context KV state:

- **Full-context requirement:** Choose a global-attention layer, never a sliding-window local layer.
- **Full temporal resolution (`kv_compress_ratio = 1`):** In architectures that temporally compress KV slots in early layers (for example, DeepSeek-V4.1 uses `compress_ratio = 2` on layers `2..19` and `compress_ratio = 1` on layers `20..39`), select a `ratio = 1` layer so exact token-level identifiers and punctuation remain unblurred.
- **Mid-to-upper stack semantic placement:** Layers around `45%–65%` of total depth balance lexical copy fidelity with contextual disambiguation. Very early layers lack semantic resolution; final layers specialize into immediate next-token geometry that top-layer target hidden states already pass to the MTP head.
- **DeepSeek-V4.1 reference choice:** Target layer `20` of `40` (`kv_source_layers = (2, 8, 14, 20)`), storing compressed latent vectors of width `head_dim = 512`, trailing rotary slice `qk_rope_head_dim = 64`, and YaRN rotary base `compress_rope_theta = 160000` (`original_seq_len = 65536`, `rope_factor = 16.0`, `beta_fast = 32.0`, `beta_slow = 1.0`).

#### Donor Sparse Index Layer (`donor_index_layer`) or Index-Free Fallback

- **Models with a sparse indexer (Sparse-MLA / DSA):** Reuse the deepest sparse index layer's committed top-`K` indices computed at the last verified prefix token `anchor - 1`. DeepSeek-V4.1 reuses layer `36` (`index_source_layers = (2, 8, 14, 20, 24, 28, 32, 36)`, `index_topk = 512`). Deep index layers reflect the final semantic retrieval query of the target model without introducing any extra indexer computation.
- **Strict causal prefix boundary invariant:** Every candidate slot index `idx` must satisfy:

$$
0 \le \text{idx} < \left\lfloor \frac{\text{anchor}}{\text{kv\_compress\_ratio}} \right\rfloor
$$

  Any index violating this bound (including `-1` padding or speculative draft positions `>= anchor`) must be masked out before softmax so zero future-token leakage occurs during training or serving.
- **Models without a sparse indexer (dense global GQA/MQA or hybrid models):** Use a zero-compute deterministic index selector (`select_committed_global_kv` in `training/global_kv_tap_reference.py`) capped at a fixed budget `K_sel` (typically `256` to `512` slots):
  1. When committed length `L_comm <= K_sel`, attend densely over all `[0, L_comm)` committed slots.
  2. When `L_comm > K_sel`, select a deterministic union of `K_sink` initial prompt tokens (for example, `16`), `K_recent` most recent committed tokens (for example, `256`), and `K_sel - K_sink - K_recent` uniformly strided middle tokens. This keeps tap attention strictly `O(K_sel)` at any context length without training or running an indexer.

### 2.2 Exact Read-Only Low-Rank Cross-Attention Formulation

Let $x \in \mathbb{R}^{B \times M \times D}$ be the pre-norm hidden state exiting the final draft block (in DeepSeek-V4.1, `mtp.2` after 4-stream manifold hyper-connection collapse `hc_pre`), with per-row token positions $p \in \mathbb{Z}^{B \times M}$ (where $p_{b,m} < 0$ marks inactive/padded rows) and live mask $\ell_{b,m} = \mathbb{I}[p_{b,m} \ge 0]$.

Let the frozen, read-only donor KV slice for each sequence consist of `K_sel` gathered slots with boolean validity mask $v \in \{0, 1\}^{B \times K_{\text{sel}}}$:
- **Compressed-latent mode (`kv_mode="compressed_latent"`):** Single shared latent tensor $C \in \mathbb{R}^{B \times K_{\text{sel}} \times d_k}$ serving as both keys and values ($K = V = C$, $d_v = d_k$).
- **Separate-KV mode (`kv_mode="gqa"`):** Separate tensors $K \in \mathbb{R}^{B \times K_{\text{sel}} \times H_{\text{kv}} \times d_k}$ and $V \in \mathbb{R}^{B \times K_{\text{sel}} \times H_{\text{kv}} \times d_v}$ with $H_{\text{tap}}$ divisible by $H_{\text{kv}}$.

The bridge computes a residual update $\Delta \in \mathbb{R}^{B \times M \times D}$ in six steps:

1. **Input RMSNorm (masked on inactive rows):**
   $$
   \hat{x} = \text{RMSNorm}(x;\, w_{\text{in}}, \epsilon) \odot \ell
   $$
2. **Low-rank query bottleneck and query projection:**
   $$
   q_{\text{low}} = \text{RMSNorm}(\hat{x} W_{q,\text{down}}^{\top};\, w_{q,\text{norm}}, \epsilon), \qquad Q = \text{reshape}(q_{\text{low}} W_{q,\text{up}}^{\top},\; [B, M, H_{\text{tap}}, d_k])
   $$
3. **Donor-matched RoPE / YaRN alignment:**
   When `rope_head_dim > 0`, apply rotary embedding using the donor KV layer's exact frequency table (`rope_theta`, YaRN ramp parameters) at query positions $\max(p, 0)$ to the trailing rotary channels `Q[..., -d_rope:]`:
   $$
   \tilde{Q} = \text{RoPE}(Q,\, p;\, \theta_{\text{donor}},\, \text{YaRN})
   $$
   For NoPE or unrotated global layers, set `rope_head_dim = 0` so $\tilde{Q} = Q$.
4. **Read-only cross-attention with learnable per-head attention sink:**
   Compute scaled dot-product logits with scale $\alpha = d_k^{-1/2}$:
   $$
   S_{b,m,h,k} = \alpha \langle \tilde{Q}_{b,m,h},\, K_{b,k,g(h)} \rangle
   $$
   where $g(h) = 0$ in compressed-latent mode and $g(h) = \lfloor h \cdot H_{\text{kv}} / H_{\text{tap}} \rfloor$ in GQA mode. Mask invalid positions where $\neg (v_{b,k} \land \ell_{b,m})$ to $-\infty$. Append a learnable FP32 per-head sink logit $s_h = \text{attn\_sink}[h]$ corresponding to a virtual zero-value token, and evaluate softmax over all $K_{\text{sel}} + 1$ entries while retaining only the first $K_{\text{sel}}$ probabilities:
   $$
   P_{b,m,h,k} = \frac{\exp(S_{b,m,h,k})}{\exp(s_h) + \sum_{k'=1}^{K_{\text{sel}}} \exp(S_{b,m,h,k'})}, \qquad O_{b,m,h} = \sum_{k=1}^{K_{\text{sel}}} P_{b,m,h,k} V_{b,k,g(h)}
   $$
   The sink logit serves two distinct purposes:
   - **Selective abstention:** Any head can route probability mass into the zero-value sink when long-range global context adds no signal to the active token, preventing noise injection on purely local continuations.
   - **NaN-free degenerate masking:** When all $K_{\text{sel}}$ entries are masked out (such as token 0 of a prompt or an empty committed prefix), $\exp(s_h) > 0$ keeps the softmax denominator finite and forces $P = 0$ and $O = 0$ with zero `NaN`s in forward or backward passes.
5. **Conditional inverse RoPE on attended output:**
   - **Compressed-latent shared-KV caches (`apply_inverse_rope_to_output = True`):** Because $K$ and $V$ share one latent tensor whose trailing `d_rope` channels are stored already rotated by key position $p_k$, the dot product $\langle \tilde{Q}(p_q), K(p_k) \rangle$ depends on relative offset $p_q - p_k$, while the weighted value sum $O = \sum_k P_k C(p_k)$ remains in key-rotated coordinates. Applying inverse RoPE at query position $p_q$ (`inverse = True`, conjugating $\exp(-i p_q \omega)$) rotates the trailing `d_rope` channels back into the query-relative frame ($p_k - p_q$):
     $$
     \tilde{O} = \text{RoPE}^{-1}(O,\, p;\, \theta_{\text{donor}},\, \text{YaRN})
     $$
   - **Separate unrotated-`V` caches (`apply_inverse_rope_to_output = False`):** In standard GQA/MQA and decoupled MLA (`c_KV` separate from `k_rope`), value vectors carry no rotary phase, so $\tilde{O} = O$ directly.
6. **Low-rank residual projection into the pre-norm draft stream:**
   $$
   o_{\text{low}} = \text{flatten}(\tilde{O}) W_{o,\text{down}}^{\top}, \qquad \Delta = (o_{\text{low}} W_{o,\text{up}}^{\top}) \odot \ell, \qquad x_{\text{out}} = x + \Delta
   $$
   The updated pre-norm hidden state $x_{\text{out}}$ then enters both the final draft RMSNorm (feeding the frozen target LM head) and any auxiliary confidence head.

#### Canonical 7-Tensor Parameter Specification

For DeepSeek-V4.1 (`D = 5120`, `H_tap = 16`, `d_k = d_v = 512`, `r_q = r_o = 256`):

| Tensor Suffix | Shape (General) | Shape (DeepSeek-V4.1) | Parameters | Init | Serving Dtype |
| --- | --- | --- | ---: | --- | --- |
| `in_norm.weight` | `[D]` | `[5120]` | `5,120` | `1.0` | `BF16` |
| `q_down.weight` | `[r_q, D]` | `[256, 5120]` | `1,310,720` | `N(0, 0.02)` | `BF16` |
| `q_norm.weight` | `[r_q]` | `[256]` | `256` | `1.0` | `BF16` |
| `q_up.weight` | `[H_tap * d_k, r_q]` | `[8192, 256]` | `2,097,152` | `N(0, 0.02)` | `BF16` |
| `attn_sink` | `[H_tap]` | `[16]` | `16` | `0.0` | `FP32` |
| `o_down.weight` | `[r_o, H_tap * d_v]` | `[256, 8192]` | `2,097,152` | `N(0, 0.02)` | `BF16` |
| `o_up.weight` | `[D, r_o]` | `[5120, 256]` | `1,310,720` | `0.0` (exact) | `BF16` |
| **Total** | | | **`6,821,136`** | | **`13,642,304 B` (`13.01 MiB`)** |

Preserve `attn_sink` in `FP32` during both training and serving to prevent BF16 exponent quantization from distorting the softmax abstention ratio.

### 2.3 Zero-Initialization Invariant (`o_up = 0`) and Gradient Wake-Up

Zero-initializing `o_up.weight` while drawing `q_down.weight`, `q_up.weight`, and `o_down.weight` from `N(0, 0.02)` establishes two properties:

1. **Exact 0-ULP step-0 parity:** Because $\Delta = o_{\text{low}} W_{o,\text{up}}^{\top} = 0$ identically at step 0, inserting `GlobalKVTap` into a pretrained MTP head leaves pre-norm states, post-norm states, draft logits, Markov logits, and confidence logits bitwise identical (`max_abs_err == 0.0`) to the base head before optimization begins.
2. **Two-step full-rank gradient wake-up:**
   - On optimizer step 1, $o_{\text{low}} \ne 0$ (because `q_down`, `q_up`, and `o_down` are non-zero), so $\partial \mathcal{L} / \partial W_{o,\text{up}} = (\partial \mathcal{L} / \partial \Delta)^{\top} o_{\text{low}}$ is immediately non-zero and full-rank up to $r_o$. Upstream parameters receive zero gradient on step 1 because $W_{o,\text{up}} = 0$.
   - Immediately after the step-1 AdamW update makes $W_{o,\text{up}} \ne 0$, step 2 propagates non-zero gradients into all seven tensors (`in_norm`, `q_down`, `q_norm`, `q_up`, `attn_sink`, `o_down`, `o_up`).

Never zero-initialize both `o_down` and `o_up`: setting both factors of a bilinear product to zero creates a saddle point with permanently zero gradients.

### 2.4 Tensor-Parallelism Design

Replicating `GlobalKVTap` across TP ranks eliminates extra collectives whenever every TP rank can read the donor KV state locally:

- **Compressed-latent MLA models (replicated KV latents):** Each TP rank already holds the complete compressed latent KV cache (`C`) for layer `donor_kv_layer`. Replicating all 7 tap tensors (`13.01 MiB` per rank) produces identical $\Delta$ on every rank with **zero extra KV VRAM** and **zero extra TP AllReduce**. During multi-GPU training with `TP > 1`, classify all 7 tap parameters as TP-replicated and average their gradients across the TP process group (`sync_replicated_grads_tp`) prior to gradient clipping so ranks remain bitwise synchronized.
- **GQA / MQA models with TP-sharded KV caches:**
  - If `H_kv < TP` (MQA or replicated KV heads), every rank already holds the full donor KV heads, so full replication works unchanged with zero AllReduce.
  - If `H_kv >= TP` (each rank holds `H_kv / TP` local KV heads), partition `H_tap` evenly across ranks (`H_tap / TP` query heads per rank attending only to rank-local KV heads) and place the tap output projection **before** the draft layer's existing attention output AllReduce (sum the local tap partial into the local attention partial before the shared reduction). This still adds **zero extra TP collectives** and **zero extra KV VRAM**.

### 2.5 Adaptation Checklist for Non-MLA Architectures

| Target Architecture Family | Donor KV Format | `kv_mode` | `apply_inverse_rope_to_output` | Donor Index Strategy | TP Layout |
| --- | --- | --- | --- | --- | --- |
| Sparse-MLA with shared latent `K=V` (DeepSeek-V4.1) | `[B, K_sel, 512]` (NVFP4 / BF16) | `compressed_latent` | `True` (last 64 dims) | Reuse deepest DSA top-512 indices (layer 36) | Replicated (`0` extra AllReduce) |
| Decoupled MLA (`c_KV` + `k_rope`, DeepSeek-V2/V3) | `K = [c_KV, k_rope]`, `V = c_KV` | `gqa` (`H_kv=1`, `d_k=d_c+d_r`, `d_v=d_c`) | `False` (`c_KV` unrotated) | Sparse indexer if present, else `sink + strided + recent` | Replicated (`0` extra AllReduce) |
| Standard GQA / MQA Transformer (Llama, Qwen, Mistral) | `K, V: [B, K_sel, H_kv, d_head]` | `gqa` (`H_tap % H_kv == 0`) | `False` | Dense if `L <= K_sel`, else `sink + strided + recent` | Fold into draft attention AllReduce (or replicate if MQA) |
| Hybrid Sliding-Window + Global (Gemma-2/3, iRoPE hybrids) | Global layer `K, V` (skip SWA layers) | `gqa` | `False` (`rope_head_dim=0` if global layer is NoPE) | Dense if `L <= K_sel`, else `sink + strided + recent` | Fold into draft attention AllReduce |
| Quantized KV Cache (FP8-E4M3 / NVFP4) | Packed quantized pages | Matches underlying attention | Matches underlying attention | Reuse target physical page table + slot translation | Dequantize on-the-fly in fused attention kernel; match training precision to serving dequantization |

---

## 3. Dual Short- and Long-Context Online Distillation Recipe

Training `GlobalKVTap` and adapting an MTP draft stack requires aligning both the data distribution and the optimization objective with live speculative verification.

### 3.1 Why Online Target Rollouts at `T=1.0` Are Mandatory

Off-policy static datasets (completions from another model, human-authored text, or greedy `T=0.0` completions when serving at `T=1.0`) induce severe teacher-student mismatch:

- Under exact speculative rejection sampling at `temperature=1.0, top_p=1.0`, a draft token $v$ is accepted with probability $\min(1, p_{\text{target}}(v) / q_{\text{draft}}(v))$, yielding expected single-step acceptance $1 - \text{TV}(q_{\text{draft}}, p_{\text{target}})$.
- Training on off-policy text teaches the draft head to put probability mass on tokens that the serving target assigns low probability to, inflating offline cross-entropy gains while reducing live serving acceptance length `AL`.
- **Mandatory protocol:** Generate every training completion directly from the unmodified frozen target model at default serving sampling (`temperature=1.0, top_p=1.0`, preserving chain-of-thought `<think>` traces and visible output). Filter records only if the draft noise/mask token ID appears inside `completion_ids` (never drop prompts for containing system tokens), and strictly deduplicate prompt IDs against all held-out evaluation suites (`training/generate_dsv41_corpus.py`).

### 3.2 Stratified Multi-Domain Prompt Mix and Dual Short/Long Context Balancing

#### Multi-Domain Prompt Stratification

Draft acceptance varies sharply across domains (high in boilerplate code and mathematical derivations, lower in open-ended dialogue). A balanced prompt pool prevents the speculator from overfitting one domain at the expense of general serving workloads. The LocalSpark corpus specification (`data/CORPUS_RECIPE.md`, built by `training/build_solospec_150m_prompts.py`) stratifies across six pools:

| Domain Pool | Share | Upstream Source | Coverage |
| --- | ---: | --- | --- |
| `v2_math` | `5%` | `nvidia/Nemotron-Post-Training-Dataset-v2` (`math`) | Symbolic derivations and proofs |
| `v2_code` | `5%` | `nvidia/Nemotron-Post-Training-Dataset-v2` (`code`) | Algorithm synthesis and editing |
| `v2_chat` | `5%` | `nvidia/Nemotron-Post-Training-Dataset-v2` (`chat`) | Instruction following and dialogue |
| `v2_stem` | `5%` | `nvidia/Nemotron-Post-Training-Dataset-v2` (`stem`) | Natural sciences and engineering |
| `cascade2_sft` | `40%` | `nvidia/Nemotron-Cascade-2-SFT-Data` | Multi-domain long-chain reasoning |
| `cascade2_rl` | `40%` | `nvidia/Nemotron-Cascade-2-RL-data` | Code, tool use, verifiable reasoning |

Reserve a stratified held-out suite (`data/eval_60_stratified.jsonl`: `60` prompts, `10` per pool) excluded from all training shards for live end-to-end serving evaluation.

#### Why Dual Short- and Long-Context Balancing Is Essential

Training batches must explicitly balance **short-context windows (`<= 4K` prefix)** and **long-context windows (`16K` to `64K+` prefix)**:

- **Short-context only starves `GlobalKVTap`:** When most anchors sit within a few hundred tokens of the prompt start, the local MTP sliding window already covers the entire prefix. `GlobalKVTap` receives weak differential signal, its `o_up` norm stalls, and long-context acceptance at `32K–256K` barely moves.
- **Long-context only degrades short-context `d1..d3`:** Long-context sequences contain long spans of near-deterministic copying and entity repetition. Optimizing exclusively on long contexts shifts MTP LoRA weights and Markov transition scores away from sharp short-context distributions, reducing `d1..d3` survival on interactive prompts.
- **Dual-context selection rule:** Mix short- and long-context windows in every optimization step (50/50 or stratified by sequence length bucket) and monitor a combined validation score:

$$
\text{val\_dual} = \frac{1}{2}\left(\text{val\_short\_al} + \text{val\_long\_al}\right)
$$

  Select checkpoints only when **both** `val_short_al` and `val_long_al` improve over step 0.

### 3.3 Two-Stage Cached-Feature Pipeline

Backpropagating through MTP + `GlobalKVTap` does not require keeping the full frozen target model resident during optimization. Decoupling target feature capture from speculator optimization cuts GPU memory by an order of magnitude and boosts optimizer throughput:

1. **Feature-Capture Pass (`--mode capture_taps` in `training/train_stage1_solodspark.py`):**
   - Run the frozen target backbone once under `torch.no_grad()` across length-sorted batches (`DP x TP`).
   - For each sampled anchor window, serialize to NVMe or `/dev/shm` shards:
     - `main_hidden_win` (`[W, P_win, D_concat]`, BF16), `main_positions`, `main_valid`
     - `block_positions`, `prev_tokens`, `targets` (shift-1 aligned), `valid`
     - `global_kv` (`[W, K_sel, d_kv]`, BF16) and `global_kv_valid` (`[W, K_sel]`, bool), strictly gathered from committed prefix slots `< anchor // kv_compress_ratio`
     - Either exact `teacher_hidden` (`[W, L, D]`, BF16) to reconstruct exact full-vocabulary logits via the frozen LM head, or compact top-`K` teacher probabilities `(teacher_topk_ids, teacher_topk_probs)` (`K = 32`) for exact residual-bucket training.
2. **Cached Data-Parallel Optimization (`--mode cached_dp8`):**
   - Load only the MTP layers (with LoRA adapters on attention projections and `main_proj`), `GlobalKVTap`, Markov and confidence heads, and the frozen embedding/LM head onto each GPU (`DP = 8, TP = 1`).
   - Stream memory-mapped feature shards (`CachedTapDataset`) with pinned-memory asynchronous H2D copies.

#### Qualified Training Evidence (Lambda Labs Donated 8x NVIDIA H100 80GB SXM5)

- **Conditions:** `8x NVIDIA H100 80GB SXM5` compute donated by **Lambda Labs**; `1,500` optimizer steps; `512` sequence units/step (`768,000` total training units); block length `L = 8`; frozen FP8 MTP weights with FP32 LoRA (`r = 256, alpha = 512` on 13 MTP modules: `mtp.{0..2}.attn.{wq_a, wq_b, wkv, wo_b}` and `mtp.0.main_proj`), trainable FP32 Markov head (`rank = 256`), confidence head, and 7-tensor `GlobalKVTap` (`16` heads, `rank = 256`, `o_up` zero-initialized); AdamW (`beta1 = 0.9, beta2 = 0.999, weight_decay = 0.01`, gradient clip `1.0`), `75`-step linear warmup to `lr = 5e-5` followed by cosine decay to `5e-7`.
- **Measurements (`results/training_curves.json`):**
  - Wall time: `621.24 s` (`10.35` minutes cached training); peak memory: `17.04 GiB/GPU`.
  - Validation loss: `1.22726 -> 1.04068` (`-15.20%`).
  - Short-context `T=1.0` validation AL: `3.23276 -> 3.43625` (`+0.20349` tokens/step).
  - Long-context `T=1.0` validation AL: `5.02111 -> 5.29590` (`+0.27479` tokens/step).
  - Dual validation score: `4.12693 -> 4.36607` (`+0.23914` tokens/step).
  - Short-context per-depth survival `S_vr(1..7)`: `[73.78, 53.98, 35.42, 22.85, 15.65, 11.38, 6.81]%` at step 0 to `[76.60, 56.85, 39.25, 25.62, 17.18, 13.13, 9.05]%` at step 1500 (gain at every depth).
  - Long-context per-depth survival `S_vr(1..7)`: `[90.14, 78.82, 67.24, 54.53, 41.30, 34.31, 21.96]%` at step 0 to `[91.96, 80.60, 70.10, 57.96, 45.06, 37.15, 28.06]%` at step 1500 (gain at every depth).
- **Conclusion:** Cached dual-context online distillation trains `GlobalKVTap` and the full MTP stack in ~10.4 minutes at `17.04 GiB/GPU`, lifting both short-context and long-context acceptance across all seven speculative depths simultaneously.

### 3.4 Loss Function, Schedule, and Monitoring Signals

#### Coupled Markov Expected-Length + Cross-Entropy Objective

For each block window, determine the online active rows $A \subseteq \{0, \dots, L-1\}$ as the accepted prefix plus the first rejected position (`row <= accepted_len` and `valid`), matching SoloSpec's reachable-decision weighting (`training/solospec_loss_and_carry.py`, `training/train_stage1_solodspark.py`). Let $q_k = \text{softmax}(z^{\text{markov}}_k / T)$ be the final Markov-coupled draft distribution (`q_markov = q_draft + markov_bias` with the noise token masked to `-1e4`), and let $p_k = \text{softmax}(z^{\text{verify}}_k / T)$ be the frozen target distribution at block position $k$:

1. **Per-position acceptance probability (full vocabulary):**
   $$
   a_k = \sum_{v \in \mathcal{V}} \min(q_k(v),\, p_k(v)) = 1 - \frac{1}{2}\|q_k - p_k\|_1
   $$
   When using cached top-`K` teacher probabilities `(t_ids, t_probs)` with residual tail mass $p_{\text{rem}} = \max(0, 1 - \sum_{i=1}^K p(t_i))$ and draft tail mass $q_{\text{rem}} = \max(0, 1 - \sum_{i=1}^K q(t_i))$:
   $$
   a_k = \sum_{i=1}^K \min(q_k(t_i),\, p_k(t_i)) + \min(q_{\text{rem}},\, p_{\text{rem}})
   $$
2. **Expected-length loss ($L_{\text{EL}}$):**
   With $n = |A|$ active positions, expected accepted length is $\mathbb{E}[L] = \sum_{j \in A} \prod_{k \le j} a_k$, and:
   $$
   \mathcal{L}_{\text{EL}} = 1 - \frac{\mathbb{E}[L]}{n}
   $$
3. **Position-decayed cross-entropy ($L_{\text{CE}}$):**
   Weight position $j$ by $w_j = \exp(-\gamma (j + 1))$ with $\gamma = 0.043$:
   $$
   \mathcal{L}_{\text{CE}} = \frac{\sum_{j \in A} w_j \cdot \text{CE}(z^{\text{markov}}_j, y_j)}{\sum_{j \in A} w_j}
   $$
4. **Auxiliary Markov L1 + confidence calibration loss:**
   For models with a confidence head predicting per-position acceptance probability $\hat{c}_j = \sigma(\text{conf\_logit}_j)$ against detached analytical target $c_j^* = \text{clamp}(1 - \tfrac{1}{2}\|q_j - p_j\|_1, 0, 1)$:
   $$
   \mathcal{L}_{\text{total}} = 2.7\,\mathcal{L}_{\text{EL}} + 0.3\,\mathcal{L}_{\text{CE}} + \lambda_{\text{markov}}\!\left(0.9\,\|q - p\|_1 + 0.1\,\text{CE}(z^{\text{markov}}, y)\right) + \lambda_{\text{conf}}\,\text{BCE}(\text{conf\_logit}, c^*)
   $$
   Default weights: `el_weight = 2.7`, `ce_weight = 0.3`, `ce_pos_decay = 0.043`, `lambda_markov = 0.5`, `lambda_conf = 0.5`, `temperature = 1.0`. For target architectures without a Markov or confidence head, set `lambda_markov = 0.0`, `lambda_conf = 0.0`, and evaluate $\mathcal{L}_{\text{EL}}$ and $\mathcal{L}_{\text{CE}}$ directly on `q_draft`.

Applying $\mathcal{L}_{\text{EL}}$ and $\mathcal{L}_{\text{CE}}$ to the **coupled** logits (`q_draft + markov_bias`) preserves the pretrained residual factorization between the MTP transformer and the low-rank Markov head from step 0. Evaluating $\mathcal{L}_{\text{EL}}$ on `q_draft` alone forces the MTP backbone to fight the Markov head and destabilizes early steps.

#### Monitoring Signals and Diagnostic Signatures

| Metric | Healthy Trajectory (DeepSeek-V4.1, 1,500 Steps) | Failure Signature and Root Cause |
| --- | --- | --- |
| `tap_o_up_norm` ($\|W_{o,\text{up}}\|_F$) | `0.0000` (step 0) -> `0.8364` (250) -> `1.1759` (500) -> `1.4064` (1000) -> `1.4176` (1500) | Stuck at `0.0`: disconnected gradient, missing `global_kv_valid`, or frozen parameter. Exploding `> 10.0`: missing `in_norm`/`q_norm` or excessive learning rate. |
| `tap_attn_sink_mean` ($\text{mean}(\sigma(s))$) | `0.5000` (step 0) -> `0.4994` (100) -> `0.5002` (500) -> `0.5013` (1500) | Saturating toward `0.0` or `1.0`: `attn_sink` cast to low precision or missing RoPE alignment with donor KV cache. |
| `val_short_al` & `val_long_al` | Short `3.2328 -> 3.4362`; Long `5.0211 -> 5.2959` | Long rises while short drops: insufficient short-context share in batch mix. Short rises while long stalls: missing long-context windows (`>= 16K`) or causal-mask bug hiding prefix keys. |
| Per-depth survival `S_vr(1..7)` | Monotonic lift at all depths (`d1..d7`) on both short and long validation | `d1` drops while `d4..d7` rise: `ce_pos_decay` too small or `el_weight` mis-scaled. |

### 3.5 Quantization-Aware Merging and Parity Verification

To achieve zero extra LoRA serving overhead, merge trained MTP LoRA adapters back into base MTP linear weights (`training/merge_stage1_mtp.py`):

1. For each adapted MTP linear module, dequantize the base weight $W_0$ to FP32 (for FP8-E4M3 + UE8M0 `32x32` block-scaled weights, expand each $32 \times 32$ power-of-two exponent scale to FP32).
2. Form the exact merged reference weight $W_{\text{ref}} = W_0 + (\alpha / r) B A$ in FP32.
3. Re-quantize $W_{\text{ref}}$ to the serving format (`FP8-E4M3` with freshly computed `32x32` `UE8M0` block scales, or `BF16` for unquantized draft layers). Leave MTP MoE experts (NVFP4/MXFP4) and all target backbone weights completely untouched.
4. Copy the 7 `GlobalKVTap` tensors (6 in `BF16`, `attn_sink` strictly in `FP32`), Markov head weights, and confidence head weights directly into the merged checkpoint without LoRA folding.
5. **Mandatory parity gate:** For every merged linear module, measure weight Frobenius error and random-input linear forward relative error `||F.linear(x, W_quant) - F.linear(x, W_ref)||_2 / ||F.linear(x, W_ref)||_2` and write per-module errors plus SHA-256 digests into `merge_manifest.json`.
   - **DeepSeek-V4.1 verified result:** 13 merged MTP modules into FP8 `32x32` + BF16 heads + 7 GlobalKVTap tensors achieved `mean_rel_fwd_err = 0.008652` (SHA-256 `5d9c46206dacfa2e...`).

---

## 4. Optional Markov-Coupled Branching Tree Head (LiteTree)

Flat linear chains commit all speculative verification budget to a single path: one uncertain token at depth 1 or 2 discards every deeper draft token. Adding a compact branching tree scorer (`LiteTree`, implemented in `training/train_litetree_hybrid.py` and `kernels/hyperflare_recipes/components/litetree_solodspark.py`) converts top-`K` marginal draft candidates into a parent-conditioned transition lattice and selects a best-first `N`-node tree.

### When a Branching Tree Head Pays Off

- **Memory-bandwidth-bound low-batch regime (`B = 1..2`):** Verifying an 8-node depth-7 tree costs nearly the same target forward latency as verifying a linear chain of width 7 or 8, because target MoE and dense linear weights are memory-bandwidth bound at small `M`. Branching hedges uncertain steps (where top-1 probability drops below ~`0.75`), directly increasing accepted tokens per round.
- **Compute-bound high-batch regime (`B >= 4..64`):** Total verified rows `B * W` saturate tensor cores. Serve adaptive linear chains (`W = 1..8`) at higher concurrency and restrict tree graphs to `B <= 2` (`SOLODSPARK_MAX_TREE_BATCH = 2`).

### Step Feature Recording Protocol

Record live draft-verify steps (`TreeStepRecorder` in `training/train_litetree_hybrid.py`) using the merged MTP + `GlobalKVTap` draft head against the unmodified frozen target model:

- For each decode step, save: root token ID, draft top-`K` candidate token IDs and log-probabilities (`K = 20`), draft hidden states (BF16), proposed tree tokens and parent pointers, target verifier top-`K` log-probabilities at every tree node, and the committed target continuation window.
- Sample target continuations with **deterministic per-(seed, position) Gumbel-max sampling** (`GumbelSampleMatch`, `temperature = 1.0, top_p = 1.0`). Because the Gumbel noise depends strictly on `(seed, sequence_position)`, any candidate tree evaluating the same prefix produces the exact same accepted path during offline replay as during live serving.

### Architecture, Training, and SWA + EMA Stabilization

The `TreeHead` module contains 17 FP32 tensors (`8,232,913` parameters for `depth = 7, K = 20, rank = 512, mlp_dim = 512, hidden_features = 32, d_embed = d_h = 5120`):
- Combines candidate/parent RMS-normalized embeddings, bilinear parent-hidden interaction queries (`Wh`, `Wu`, `Wv`, `M`, `g`, `gh`), neighbor-rank features (`q`), a compact SiLU MLP (`mlp.0`, `mlp.2`), slot and repeat biases (`T`, `eq`, `bn`, `log_a`), and an optional rank-256 **DSpark Markov Fusion Sidecar** (`litetree/markov_fusion.safetensors`) initialized from the distilled Markov head with per-depth sigmoid gates initialized at logit `-2.0` ($\sigma(-2.0) \approx 0.119$).
- **Objective:** Path-probability weighted node cross-entropy over `K + 1` outcomes (`K` candidates plus `none`), weighting each tree node by its exact target reach probability from the root.
- **Optimization:** AdamW (`betas = (0.9, 0.98)`, `weight_decay = 0.03`, gradient clip `1.0`), lower learning rate on wide embedding/hidden projections (`lr_wide = 6e-5`) vs compact MLP/gate parameters (`lr = 3e-4`), linear warmup + cosine decay to `5%` floor, candidate dropout `0.5`, hidden dropout `0.1`.
- **Stabilization:** Uniform **Stochastic Weight Averaging (SWA)** starting at epoch 2 combined with Exponential Moving Average (**EMA `0.995`**), selecting the best checkpoint strictly by exact best-first heap tree replay AL on group-split (prompt-disjoint) validation data.
- **DeepSeek-V4.1 verified evidence (`results/training_curves.json`, Lambda Labs 8x H100 SXM5):**
  - Dataset: `63,381` training steps, `4,702` validation steps, `6,063` held-out test steps (`litetree_nodes = 8, litetree_depth = 7`).
  - Result: Held-out validation AL lifted from `3.2237` (stock) to `3.2948` (`+0.0710`, KL `0.9734 -> 0.6969`, best SWA epoch 10); held-out test AL (`n = 6,063`) lifted from `3.2395` to `3.3066` (`+0.0671`, standard error `0.0244`).

### Mathematical Losslessness

Both flat linear chains and branching LiteTree proposals are verified in parallel by the unmodified frozen target model inside packed verification graphs using exact multi-rank vocabulary-parallel rejection sampling (`T = 1.0, top_p = 1.0`). Tree topology changes only the proposal candidate set; the marginal distribution of emitted tokens remains mathematically identical to autoregressive decoding from the frozen target model.

---

## 5. Serving and Latency-Parity Checklist

Higher acceptance length yields net wall-clock speedup only when the speculative overhead per round stays well below the saved verification time. On 4x RTX PRO 6000 Blackwell TP4 serving DeepSeek-V4.1 (`b1_w8` graph duration ~`5.25 ms`), a `+0.15` token/step AL gain represents ~`6%` more tokens per round, leaving a hard serving budget of **under ~`20 us` per captured decode graph** for `GlobalKVTap` and all auxiliary tree/Markov logic.

Use this six-point engineering checklist before shipping any adapted speculator to production:

### 1. Fuse the GlobalKVTap Tail and Overlap Slot Translation (`M <= 64`)
- **Problem:** Launching naive PyTorch `RMSNorm -> Linear -> RoPE -> gather-dequant -> bmm -> softmax -> bmm -> inv-RoPE -> Linear -> residual add -> final RMSNorm` adds 10+ small CUDA kernels and intermediate HBM round-trips, costing `> 100 us` per graph.
- **Required implementation (`PreparedGlobalKVTap._forward_b12x_mla_fused`):**
  - Fuse draft residual collapse + `in_norm` (`_draft_collapse_and_rmsnorm_kernel`).
  - Overlap sparse index-to-physical-slot translation and RoPE angle computation (`_global_kv_tap_map_slots_table_kernel`) on an auxiliary CUDA stream behind `q_down` split-K, `q_norm`, and fused `q_up + RoPE`.
  - Execute cross-attention directly against packed quantized donor KV pages (for example, `PreparedCompressedMLA` reading 288-byte NVFP4 pages directly with `swa_width = 0`), avoiding explicit KV gather-dequantize buffers.
  - Fuse `o_down + inverse RoPE` split-K, then fuse `o_up + residual add + partial sum-of-squares emission` (`_global_kv_tap_o_up_epilogue_kernel`) directly into the final draft RMSNorm.
  - Extend the fused small-`M` path up to `M <= 64` (switching to batched extend-mode attention above that threshold).
- **Verified impact:** `-25.1 us` at `B = 8`, bringing total `b1_w8` (`32K C=1`) graph latency to `5.254 ms` vs `5.235 ms` baseline (`+19 us`, `0.36%` total overhead including `GlobalKVTap`).

### 2. Fuse Auxiliary Draft Projections, Shortlists, and KV Commits
- Use shared-`A` split-K BF16 Tensor-Core GEMV (`DualBf16TCGemv`, `-9.8 us` at `B = 1..4`) for small-`M` dual projections.
- Fuse full-row Markov top-`K` shortlisting (`TILE = 128`, `-6.2 us`, bit-exact `0.000e+00` error) and LiteTree embedding-RMSNorm-prior prologue plus unpack/confidence epilogue (`-9.5 us`).
- Batch multi-layer tree KV commits (6 layers per launch) and fuse hidden-state + auxiliary-table commits, enabling Programmatic Dependent Launch (PDL) on SM120 decode Triton kernels (`73` same-stream PDL graphs per rank).

### 3. Collapse Vocabulary-Parallel Verification to 2 Kernels and 1 `AllGather`
- Multi-pass vocabulary-parallel rejection sampling over sharded logits adds repeated global reductions across TP ranks.
- Collapse per-rank local summaries and rejection sampling into a **2-kernel, 1-AllGather** vocabulary-parallel verifier (`PreparedVPTreeVerifier`).
- **Verified impact:** `-4.9 us` at `B = 1` and `-180.3 us` at `B = 64` with `9.5e-7` numerical parity against full-gather FP32 verification.

### 4. Enforce TP-Consensus Kernel Autotuning on Heterogeneous GPUs
- **Failure mode:** On mixed-SKU or thermally skewed TP ranks (for example, 300 W Max-Q paired with 450 W Workstation RTX PRO 6000 GPUs), independent per-rank autotuning allows a noisy single-rank win to persist a `split_k > 1` GEMV configuration last-writer-wins into shared cache. During CUDA graph capture, `split_k > 1` silently injects auxiliary `Memset` and reduction kernels across every layer (`40x Memset` + `40x _rotate_grouped`), adding `> 400 us` per `B = 1` tree graph.
- **Required fix (`flashinfer` `b617513ae`):** Enforce TP-consensus tuning selection across ranks, block non-leader cache overwrites, and penalize small-`M` `split_k > 1` plans during graph capture.
- **Verified impact:** Recovered `-432 us/graph` on `B = 1` tree verification.

### 5. Guard the Speculative Scheduler Cost Model Against Low-Occupancy Bucket Leakage
- **Failure mode:** Under adaptive speculative verification, an under-filled larger batch bucket (such as `b4_w8`) can backward-clamp its estimated per-token cost and hijack single-stream `C = 1` decode rounds, wasting `> 3 ms` per round on padded batch rows.
- **Required fix (`hyperflare-inference` `c8566a6c`):** Weight bucket selection by actual active execution occupancy so oversized buckets cannot outbid properly sized buckets at low concurrency.
- **Verified impact:** Reduced `b4_w8` leakage during `eval_60 C=1` from `1,076` rounds to `4` rounds.

### 6. Run the Full Losslessness and Multi-Regime Parity Gate
Before deploying or publishing any adapted package, pass every check below on identical engine software and hardware:

1. **Zero target weight drift:** Verify cryptographic SHA-256 equality on all frozen target backbone weights.
2. **Step-0 0-ULP tap parity:** Verify `max_abs_err == 0.0` between base draft output and zero-initialized `GlobalKVTap` output (covered by `training/global_kv_tap_reference.py`).
3. **Default sampling (`T = 1.0, top_p = 1.0`) A/B matrix:** Never validate solely at `T = 0.0`. Measure live throughput, graph latency (`ms/graph`), acceptance length (`AL`), raw acceptance rate, and depth-1 survival `S_vr(1)` across short (`0K`), mid (`32K`), ultra-long (`128K`, `256K`) decode, cold prefill (`8K–128K`), and held-out multi-domain prompts (`eval_60`, `eval_210`) at multiple concurrencies (`C = 1` through `C = 64`), with zero repetition loops and zero server errors.
4. **Live reference parity benchmark (DeepSeek-V4.1 LocalSpark vs Native DSpark on Hyperflare v0.7.7, `alpha = 1.0`, `T = 1.0`):**
   - `16/25` decode and held-out throughput wins (`4/5` at `256K` context, up to `2,404.3 tok/s`), `17/25` AL wins, `18/25` `S_vr(1)` wins, `5/5` held-out raw acceptance wins (`+0.8 pp` to `+7.8 pp`), and `3/4` cold prefill wins (`63,125 tok/s` at `128K`).
   - Per-graph latency parity: `b1_w8` (`32K C=1`) `+19 us` (`5.254` vs `5.235 ms`), `b1_w8` (`eval_60 C=1 cold`) `-21 us` faster, `b4_w8` (`0K C=4`) `+9 us`, `b16_w8` (`eval_210 C=16`) `-23 us` faster, `b64_w8` (`eval_60 C=60`) `-661 us` faster, `256K C=32` `-2.30 ms` faster.

---

## Credits and Reference Files

- **Compute donation:** **Lambda Labs** (`lambda.ai`) donated the `8x NVIDIA H100 80GB SXM5` GPU compute used for dual-context online distillation, MTP + `GlobalKVTap` training, and Markov-coupled LiteTree optimization.
- **Standalone reference implementation:** [`training/global_kv_tap_reference.py`](../training/global_kv_tap_reference.py)
- **Production DeepSeek-V4.1 training and merge code:** [`training/dsv41_core.py`](../training/dsv41_core.py), [`training/train_stage1_solodspark.py`](../training/train_stage1_solodspark.py), [`training/solospec_loss_and_carry.py`](../training/solospec_loss_and_carry.py), [`training/merge_stage1_mtp.py`](../training/merge_stage1_mtp.py), [`training/train_litetree_hybrid.py`](../training/train_litetree_hybrid.py)
- **Serving kernels and tests:** [`kernels/hyperflare_recipes/recipes/deepseek41/solospec_weights.py`](../kernels/hyperflare_recipes/recipes/deepseek41/solospec_weights.py), [`kernels/hyperflare_recipes/recipes/deepseek41/solodspark.py`](../kernels/hyperflare_recipes/recipes/deepseek41/solodspark.py), [`kernels/hyperflare_recipes/components/litetree_solodspark.py`](../kernels/hyperflare_recipes/components/litetree_solodspark.py), [`kernels/tests/test_deepseek41_v4_dspark_tap_cuda.py`](../kernels/tests/test_deepseek41_v4_dspark_tap_cuda.py)
- **Verified training curves and benchmark JSON:** [`results/training_curves.json`](../results/training_curves.json), [`results/benchmarks_summary.json`](../results/benchmarks_summary.json), [`data/CORPUS_RECIPE.md`](../data/CORPUS_RECIPE.md), [`CREDITS.md`](../CREDITS.md)
