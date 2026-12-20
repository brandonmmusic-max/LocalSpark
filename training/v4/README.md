# LocalSpark v4 Training & Evaluation Pipeline (`DeepSeek-V4.1-Flash-1214`)

Sanitized, reproducible training, Stage-0 warm-start, merging, LiteTree recalibration, and evaluation scripts for **LocalSpark v4** on `8x NVIDIA H100 80GB SXM5` (compute donated by **Lambda Labs**).

## Pipeline Components

| Script | Role |
| --- | --- |
| `build_v4_surgical_corpus.py` | Constructs the disjoint `T=1.0` training (`10,192` sequences), validation (`384` sequences), and held-out long-copy (`16` sequences, `18K` to `41K` tokens) splits, dropping all `T=0` records (`55,459` dropped) and enforcing zero source-ID and prompt-hash overlap against `eval_60`, `eval_210`, and the `380`-anchor `scry_probe` suite. |
| `dsv41_core.py` | Frozen `DeepSeek-V4.1-Flash-1214` backbone and MTP model implementation supporting `pre_mtp1_ffn` (`mtp.1.global_kv_tap`) and `pre_mtp2_ffn` (`mtp.2.global_kv_tap`) `GlobalKVTap` placements, score-ranked `L36_widen8` sparse-index right-widening (idea credited to Repne Scasb on Discord), serving-parity NVFP4 global-KV quantizers, and the `dpal_tv_kl` (`98% TV + 2% KL`) D-PAL survival-weighted objective. |
| `fp4_fp8_frozen_autograd.py` | Frozen MXFP4/FP8 autograd wrappers and `FullParamMXFP8Linear` with native `1x32` row-wise MXFP8 quantization-aware training (STE). |
| `stage0_init_globalkvtap_v4.py` | Single-H100 Stage-0 initializer (`245.6 s`): eigendecomposes Layer-37 copy-head query covariance (`93.22%` variance explained at `q_rank = 256`), trains a NoPE-only `layer20_kv_nope -> token_id` rank-`256` value decoder over `4,000,000` cached tokens (`76.23%` val top-1, `83.53%` val top-5), and solves FP64 primal ridge regression (`lambda = 500`) mapping `pre_mtp1_ffn` / `pre_mtp2_ffn` streams into the Layer-37 query subspace (`train_Q_cos = 0.8769` / `0.8776`). |
| `train_stage1_solodspark.py` | Distributed `TP=8` cached tap capture (`L36_widen8` + Stage-0 artifacts) and `DP=8` cached Stage-1A (`tap_only`) and Stage-1B (`tap_plus_mtp12_ffn` with `1x32` MXFP8 QAT on the 6 virgin `mtp.{1,2}.ffn.shared_experts.{w1,w2,w3}` weights and `dpal_tv_kl`, `lk_lambda = 0.02`, `beta_base = 0.0`). |
| `eval_scry_probe_v4.py` | Exact `T=1.0`, `top_p=1.0` full-`129,280`-vocabulary Leviathan acceptance-length evaluator over `380` held-out anchors (`10` sequences: `200` on-policy + `180` long-copy at `12K` to `23.5K` distance) with NVFP4 global-KV serving parity and copied-span attention diagnostics (`sp17_pct`, `sink_pct`). |
| `merge_stage1_mtp.py` | Merges the selected Stage-1B checkpoint into `1x32` MXFP8 (`mtp_merged.safetensors`, `mean_rel_fwd_err = 0.00554`), folds per-head `head_gate` scalars into `mtp.1.global_kv_tap.o_down.weight` for exact 7-tensor Flare compatibility, and strips stale `mtp.2.global_kv_tap` keys. |
| `train_litetree_hybrid.py` | Records `TP=8` live draft-verify steps with `pre_mtp1_ffn` + `L36_widen8` (`67,982` train / `5,823` val / `5,711` test steps) and trains the recalibrated 8-node depth-7 Markov-fused LiteTree head (`freeze_markov = true`, `freeze_gate0 = true`, EMA `0.995`). |
| `eval_localspark_al.py` | `TP=8` online `T=1.0` speculative evaluator across fixed tree widths (`V=4, 8, 16`) and dynamic `V*` over `eval_60` and `eval_long_copy_16`. |
| `run_localspark_v4_pipeline.sh` | Resumable end-to-end 8x H100 orchestration driver invoking all stages with automatic checkpoint stamping and selection gates. |

## Credits

- **Compute donation:** **Lambda Labs** (`lambda.ai`) donated the `8x NVIDIA H100 80GB SXM5` GPU compute used for corpus feature capture, Stage-0 warm-start initialization, Stage-1A/1B training and ablations, LiteTree v4 recalibration, and online `T=1.0` evaluation.
- **Right-widening index idea:** **Repne Scasb on Discord** proposed right-widening sparse indexer top-k peaks to cover multi-token speculative continuations (`L36_widen8`).
