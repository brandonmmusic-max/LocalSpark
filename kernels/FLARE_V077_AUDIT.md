# GlobalKVTap and LiteTree at C=1 on Hyperflare v0.7.7

## Scope and compatibility

[UPSTREAM_BASE.txt](UPSTREAM_BASE.txt) separates **patch application bases** from the
[verified serving stack](../README.md#credits). The latter is inference `e6ec8ebc` plus
occupancy guard `c8566a6c`, recipes `62f71150`, FlashInfer `b0e67f2f8` plus TP-consensus
autotune persistence `b617513ae`, and SoloSpec `054ba23889a14c2757ccd1f12d75d0833759fdb0`.
The v0.7.5 rebase artifacts are superseded for serving, not retargeted. The patches
still describe their original trees. Neither clean application to v0.7.7 nor binary
compatibility follows from those pins. In particular, the archived recipe gates its
small-M tap at 32 rows; the release notes describe an expanded path through 64.

The [standalone tap](hyperflare_recipes/recipes/deepseek41/fused_global_kv_tap.py)
accepts the seven bridge tensors or `GlobalKVTapWeights`. It consumes unpacked K/V,
not a page table or NVFP4 records. It does not change the runtime dispatch, published
package, TP consensus, or verifier. Replacing the packed path would require accounting
for any new gather/dequantization work. Do not charge a pre-existing dense cache and a
freshly unpacked cache the same latency.

## What the measurements establish

The [held-out table](../README.md#3-held-out-multi-domain-suites-eval_60--eval_210-t10)
reports `eval_60 C=1 Warm` at 484.2 versus 501.2 tok/s (-3.39%) despite 59.4% versus
51.6% raw acceptance. At `128K C=1`, 5.422 versus 5.339 ms is **+83 us/round**. The
acceptance length gain (2.379 versus 2.350, about 1.23%) is smaller than the 1.55%
round-time increase. With one request there is little other work to hide dependent
reductions, short depth waves or event waits. Raw acceptance alone does not measure
tokens per unit time. These are whole-workload comparisons, not tap timings. Bucket
selection, overlap and the distribution of accepted paths also matter. The occupancy
guard already reduced `b4_w8` leakage; the remaining gap cannot be assigned to one
kernel from the aggregate data.

## Tap ledger: b1_w8

`analyze_tap_launch_profile(1, 8, 512, FusedGlobalKVTapConfig())` models one rank,
all rows live, `D=5120`, `H=16`, `dk=dv=512`, `r_q=r_o=256`, 64 rotary channels.
Counts are exact for the stated logical operations and tensor boundaries, **not** a
hardware trace. Count one read of each distinct input per operation and one write of
each output, assuming reuse across CTAs within an operation. A named intermediate
costs its size twice. Cache hits, CTA reloads, spills, allocator traffic, internal MLA
kernels, layout conversions and graph replay costs require device profiling.

| Delta-only path | Launches | Stream waits | Intermediate bytes written | Read bytes | Write bytes | Total bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `unfused_reference` | 14 | 0 | 1,568,768 | 16,346,496 | 1,650,688 | 17,997,184 |
| `splitk_prepared_v075` | 9 | 2 | 796,704 | 14,672,936 | 878,624 | 15,551,560 |
| `fused_c1_fastpath` | 4 | 0 | 266,240 | 14,519,616 | 348,160 | 14,867,776 |

Common inputs are 13,642,304 bytes of BF16 weights including 16 FP32 sinks, plus
81,920 bytes of BF16 hidden state. Output is 81,920 bytes. Positions are int64 (64
bytes per pass). Each dense path reads a 512-byte validity mask and two 2,048-byte
FP32 rotary slices. The baseline reads positions five times and the shared 524,288-byte
latent twice; the four-launch model reads positions four times and the latent once per
attention operation. No extra residual, final norm or steering input is charged here.
The table retains the original row-kernel comparator, not the new CUDA launch count.

### Unfused six-step contract

The [bridge](../training/global_kv_tap_reference.py) defines the math. The 14-op
accounting groups scale with masking and treats sink softmax as one operation; eager
PyTorch can issue additional casts, concatenations and reductions. Each listed buffer
is BF16 unless labeled FP32.

| Step | Serial operations | Materialized edges (bytes per write, then read) |
| --- | --- | --- |
| 1 | Input RMSNorm, gate by position | `x_norm` 81,920; `masked_x` 81,920 |
| 2 | Q down, rank RMSNorm, Q up | `q_raw` 4,096; `q_low` 4,096; `q` 131,072 |
| 3 | Donor YaRN rotation | `q_rot` 131,072 |
| 4 | QK, scale/mask, sink softmax, PV | FP32 `scores`, `masked_scores`, `probs` 262,144 each; `attended` 131,072 |
| 5 | Inverse rotation | `attended_irope` 131,072 |
| 6 | O down, O up, inactive gate | `o_low` 4,096; `delta` 81,920; final output |

### Prepared small-M path

In [PreparedGlobalKVTap](patches/hyperflare_recipes_localspark.patch#L10658),
`_forward_b12x_mla_fused` follows the initial masked RMSNorm. The nine boundaries are:

1. Masked norm writes `x_norm` (81,920).
2. Slot mapping writes physical indices (16,384), lengths (32) and angles (2,048).
   The auxiliary stream waits for main, `order_barrier` records ordering, and main
   waits for the auxiliary stream after Q up. These are two stream edges, not host
   synchronizations. Same-stream mapping has neither wait.
3. Q down splits `5120` into 20 partitions, writing FP32 `q_part` (163,840).
4. Reduction plus Q norm rereads all partitions and writes `q_low` (4,096).
5. Q up rotates inline, writing `q` (131,072). It recomputes angles from frequencies
   even though the mapper also produces angles for the output path.
6. Packed MLA consumes mapped slots and writes `attended` (131,072). It already avoids
   the dense score/probability edges at this interface.
7. Inverse rotation plus O down writes 32 FP32 partitions, `o_part` (262,144).
8. Reduction reads those partitions and writes `o_low` (4,096).
9. O up writes the result. With the optional draft tail, residual addition is already
   fused, but 80 FP32 partial sums per row (2,560 bytes) and a separate final RMSNorm
   launch remain. The tail also returns the pre-norm result; the standalone tap returns
   only the requested final tensor.

External inputs beyond weights and hidden state: three position passes, 512 packed
288-byte records, one int32 index and page lookup per selection, one int64 anchor and
two reads of 32 FP32 frequencies. This assumes direct selected indices, not a state-row
lookup. The unprepared fallback instead gathers/dequantizes, runs separate norms and
rotations, and writes BF16 scores and probabilities around two batched products.

### Standalone CUDA dispatch

With query and value widths and both ranks at least 16, CUDA uses tiled projections
and grouped attention. The first pass caches contiguous projection weights in the
activation dtype. Warm up after loading or changing weights and before graph capture;
recapture after changing weights. In-place updates invalidate versioned views.

At `b1_w8`, masked RMSNorm precedes split-K Q down and reduction with rank RMSNorm.
Q up rotates inline. Each attention tile shares keys across 16 queries. At 512 slots,
16 partitions write FP32 numerators, peaks and masses. Only partition zero counts the
sink. The merge rescales all partitions to one peak and applies inverse RoPE. With
enough query tiles the attention kernel instead writes the result directly. Split-K
O down, reduction and O up with optional residual finish the round. A requested final
RMSNorm consumes per-tile sums of squares in one additional launch. No auxiliary
stream is used. These extra boundaries trade scratch space for more independent CTAs;
measure graph latency on the device rather than inferring it from logical bytes.

### Original four kernels (small-geometry fallback)

1. One CTA gates a row, normalizes it, streams Q-down tiles and normalizes the rank
   vector. Only `q_low` (4,096 bytes) leaves the CTA.
2. Q up rotates the trailing pairs before storing `q` (131,072).
3. Within each 64-slot tile, check bounds, validity and the exclusive compressed
   prefix before loading K/V. Start FP32 `(max, mass, numerator)` at `(sink, 1, 0)`.
   Rescale mass and numerator on each new maximum. Empty or entirely masked input
   leaves `(sink, 1, 0)` unchanged. Inverse rotation, when enabled, precedes the
   `attended` store (131,072). No score matrix or repeated slot table is written.
4. Each row keeps O down, O up, optional residual add and optional draft RMSNorm in
   one CTA. Inactive rows store positive zero even if the residual is nonzero.

No auxiliary stream is used. The two split buffers alone account for 851,968 bytes
of eliminated round trips. Lower launch count does not guarantee lower latency:
single-row CTAs trade parallelism for locality. Compare register pressure, occupancy,
cache reuse and elapsed graph time on both target architectures before routing traffic.

For `--steering-sidecar`, a hook can return the steered pre-norm stream. A supplied
scaled delta follows the hook and enters the first norm, not the final residual add.
An absent or zero host scale skips both. A device delta scale is tested in the CTA;
a device-controlled hook requires a pure `torch.cond` branch. Hook work is opt-in and
outside the four-launch count. The tap never writes donor storage.

## LiteTree serialization

The [round](hyperflare_recipes/recipes/deepseek41/solodspark.py#L791) and
[scorer](hyperflare_recipes/components/litetree_solodspark.py#L6452) expose separate
sources of dependency. Do not count a graph ordering annotation as a kernel or a wait.

- **Preparation.** Root gather/RMSNorm, projection and layer norm precede optional
  Markov embedding gather and depth-zero logits. The pipelined scorer consumes the
  logits but not the separately gathered `p_emb_root`. Hidden preparation writes
  normalized rows, `Wh` projections, normalized parent features and `M/Wm` projections
  before finalizing three context terms. With split head and overlap there are two
  main-to-aux waits (root behind backbone, hidden behind LM head) and one shared join.
- **VP selection.** `PreparedVPMarkovShortlists._run_depth` feeds parent IDs and
  log-probabilities to the next depth. Single-parent TP selection runs local chunks,
  optional tree reduction, packet packing, AllGather and global merge. Two-parent
  mixing uses a candidate union. General mixtures additionally exchange log-sum-exp
  statistics and reread component logits for mixture top-K. Those dependencies cannot
  simply be removed or replaced by rank-local selection.
- **Scoring.** Each `_litetree_run_depth_wave_into` launches embedding/RMSNorm/prior,
  `Wu/Wv` projection (`Wv` only at the last depth), then a post-projection wave.
  It writes normalized parents, split bilinear and MLP results, Markov bias and
  priors. The previous depth's lookahead/log-softmax/Hedge consumes these while the
  next shortlist runs. A final standalone epilogue drains the last wave. Seven
  auxiliary waits and one main join protect reused scratch and the completed lattice.
  `order_barrier` also anchors the six interleaved waves.
- **After scoring.** Lattice sort writes ordered scores and ranks for a dependent
  best-first walk. The optional rank-zero tree pack, collective and unpack precede
  confidence publication, early Engram work and verification metadata. Keep consensus
  and accepted-path dependencies. The later context and draft-KV commit fork/join
  is outside the scorer and must not be charged to every depth.

`estimate_litetree_c1_overhead(1)` counts 140 candidate rows and 2,940 score elements.
The pipelined scorer uses `3 * 7 + 1 = 22` launches and eight waits. The existing
same-stream `_score_cuda_impl` batches the seven depths into seven launches (including
parent normalization and Markov bias) with no scorer waits. Saving 15 small launches
and eight event edges can reduce exposed microseconds at B=1, but loses overlap with
VP selection. Preparation and collectives are excluded from both counts. Compare both
schedules on matched buckets and accepted paths; no timing gain is inferred here.
