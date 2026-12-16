#!/usr/bin/env bash
# 8x NVIDIA B300 SXM6 PC (SM103, 268.6 GiB HBM3e/GPU, 2.7 TiB RAM, 1.4 TiB /dev/shm)
# training launcher for DeepSeek-V4.1-Flash-1214 SoloDSpark (Stage 1) and One-Pass SoloSpec (Stage 2A).
#
# Presets (effective blocks/step invariant: 512 Stage 1, 1024 Stage 2A; Stage 2A geometry W=16 = V=8, P'=1, D=7, pvd_pool_k6):
#   ./launch_b300_training.sh stage1_capture_dp4tp2   # DP4 x TP2 batched tap capture into /dev/shm
#   ./launch_b300_training.sh stage1_cached_dp8       # DP8 x TP1 mmap /dev/shm taps (32 win/mb x 2 accum = 512 blocks/step)
#   ./launch_b300_training.sh stage1_live_dp4tp2      # DP4 x TP2 live 40L backbone + mtp.0..2 + GlobalKVTap (4 seq/mb x 4 accum = 512 blocks/step)
#   ./launch_b300_training.sh stage1_merge            # Merge Stage 1 r=256 LoRA deltas back into mtp.0..2 FP8
#   ./launch_b300_training.sh stage2a_dp4tp2          # DP4 x TP2 One-Pass W=16 full_mla pvd_pool_k6 (ckpt_every=2, 2 seq/mb x 16 accum = 1024 blocks/step)
#   ./launch_b300_training.sh stage2a_compact_dp4tp2  # DP4 x TP2 One-Pass W=16 compact_mla (wq_a,wkv,wo_b) pvd_pool_k6 (ckpt_every=2, 1024 blocks/step)
#   ./launch_b300_training.sh stage2a_wob_dp4tp2      # DP4 x TP2 One-Pass W=16 wo_b_only pvd_pool_k6 (ckpt_every=2, 1024 blocks/step)
#   ./launch_b300_training.sh stage2a_dp2tp4_nockpt   # DP2 x TP4 One-Pass W=16 pvd_pool_k6 (ckpt_every=0, 4 seq/mb x 16 accum = 1024 blocks/step)
#   ./launch_b300_training.sh stage2_svd              # Exact QR-SVD r=256 -> r=128 + Hyperflare PR #432 export
#   ./launch_b300_training.sh stage2_polish           # DP4 x TP2 1500-step r=128 cosine polish (W=16 pvd_pool_k6, 1024 blocks/step)
#   ./launch_b300_training.sh litetree_record_dp4tp2  # DP4 x TP2 Gumbel-max tree step recorder (n_nodes=8, T=1.0, top_p=1.0)
#   ./launch_b300_training.sh litetree_train          # TreeHead SWA trainer + strict 17-tensor PR #432 export
#   ./launch_b300_training.sh bench_speed             # 30-second SM103 kernel + DP4xTP2 vs DP2xTP4 step benchmark

set -euo pipefail

STAGE="${1:-}"
shift || true

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK_DIR="${WORK_DIR:-/data/dsv41-solospec}"
if [[ -f "$WORK_DIR/env.sh" ]]; then
  # shellcheck disable=SC1091
  source "$WORK_DIR/env.sh"
fi

PYTHON="${TRAIN_PYTHON:-$WORK_DIR/venv-train/bin/python}"
TORCHRUN="${TRAIN_TORCHRUN:-$WORK_DIR/venv-train/bin/torchrun}"
MODEL_DIR="${MODEL_DIR:-$WORK_DIR/models/DeepSeek-V4.1-Flash-1214}"
CORPUS_DIR="${CORPUS_DIR:-$WORK_DIR/corpus}"
RUNS_DIR="${RUNS_DIR:-$WORK_DIR/runs}"
SHM_DIR="${SHM_DIR:-/dev/shm/dsv41_scratch}"

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export DSV41_DEQUANT_CHUNK_N="${DSV41_DEQUANT_CHUNK_N:-16384}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-16}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"
export DSV41_INFERENCE_DIR="${DSV41_INFERENCE_DIR:-$MODEL_DIR/inference}"
export PYTHONPATH="$SCRIPT_DIR:${PYTHONPATH:-}"

case "$STAGE" in
  stage1_capture_dp4tp2)
    # 8x B300 DP4 x TP2 (~147 GiB/GPU weights, ~121 GiB/GPU free; 4 x 188.8 = 755 GiB Engram RAM).
    exec "$TORCHRUN" --standalone --nproc_per_node=8 \
      "$SCRIPT_DIR/train_stage1_solodspark.py" \
      --mode capture_taps \
      --model-dir "$MODEL_DIR" \
      --corpus-path "$CORPUS_DIR" \
      --taps-dir "$SHM_DIR/stage1_taps" \
      --output-dir "$RUNS_DIR/stage1_capture_dp4tp2" \
      --tp-size 2 --block-len 16 --windows-per-seq 8 --capture-topk 32 \
      --seqs-per-microbatch 4 \
      "$@"
    ;;
  stage1_cached_dp8)
    # DP8 x TP1 over mmap /dev/shm taps: 8 ranks * 32 windows/mb * 2 grad_accum = 512 blocks/step.
    exec "$TORCHRUN" --standalone --nproc_per_node=8 \
      "$SCRIPT_DIR/train_stage1_solodspark.py" \
      --mode cached_dp8 \
      --model-dir "$MODEL_DIR" \
      --taps-dir "$SHM_DIR/stage1_taps" \
      --output-dir "$RUNS_DIR/stage1_solodspark_dp8" \
      --tp-size 1 --block-len 16 --passes 3 --carry-topk 8 \
      --lora-rank 256 --lora-alpha 512 --lr 1e-4 --warmup-steps 100 --max-steps 15000 \
      --seqs-per-microbatch 32 --grad-accum-steps 2 --save-steps 500 \
      "$@"
    ;;
  stage1_live_dp4tp2)
    # DP4 x TP2 live backbone + mtp.0..2 + GlobalKVTap: 4 DP * 4 seq/mb * 4 grad_accum * 8 win/seq = 512 blocks/step.
    exec "$TORCHRUN" --standalone --nproc_per_node=8 \
      "$SCRIPT_DIR/train_stage1_solodspark.py" \
      --mode live_dp4_tp2 \
      --model-dir "$MODEL_DIR" \
      --corpus-path "$CORPUS_DIR" \
      --output-dir "$RUNS_DIR/stage1_solodspark_live_dp4tp2" \
      --tp-size 2 --block-len 16 --passes 3 --windows-per-seq 8 --carry-topk 8 \
      --lora-rank 256 --lora-alpha 512 --enable-global-kv-tap \
      --lr 1e-4 --warmup-steps 100 --max-steps 15000 \
      --seqs-per-microbatch 4 --grad-accum-steps 4 --save-steps 500 \
      "$@"
    ;;
  stage1_merge)
    STAGE1_SRC="${STAGE1_DIR:-$RUNS_DIR/stage1_solodspark_dp8/final}"
    if [[ ! -d "$STAGE1_SRC" && -d "$RUNS_DIR/stage1_solodspark_live_dp4tp2/final" ]]; then
      STAGE1_SRC="$RUNS_DIR/stage1_solodspark_live_dp4tp2/final"
    fi
    exec "$PYTHON" "$SCRIPT_DIR/merge_stage1_mtp.py" \
      --base-model-dir "$MODEL_DIR" \
      --stage1-dir "$STAGE1_SRC" \
      --output-dir "$RUNS_DIR/stage1_mtp_merged" \
      --output-dtype fp8 --heads-dtype bf16 \
      "$@"
    ;;
  stage2a_dp4tp2)
    # DP4 x TP2 One-Pass W=16 (V=8, P'=1, D=7, full_mla, pvd_pool_k6): 4 DP * 2 seq/mb * 16 accum * 8 win = 1024 blocks/step.
    exec "$TORCHRUN" --standalone --nproc_per_node=8 \
      "$SCRIPT_DIR/train_stage2_onepass_solospec.py" \
      --model-dir "$MODEL_DIR" \
      --corpus-path "$CORPUS_DIR" \
      --output-dir "$RUNS_DIR/stage2a_onepass_w16_r256_dp4tp2" \
      --tp-size 2 --lora-target-set full_mla --lora-rank 256 --lora-alpha 512 \
      --block-len 8 --passes 3 --windows-per-seq 8 --carry-topk 8 \
      --draft-routing-mode verifier_pool --draft-topk 6 \
      --checkpoint-every 2 \
      --lr 1e-4 --warmup-steps 100 --max-steps 25000 \
      --seqs-per-microbatch 2 --grad-accum-steps 16 --save-steps 500 \
      "$@"
    ;;
  stage2a_compact_dp4tp2)
    # DP4 x TP2 One-Pass W=16 compact_mla (wq_a, wkv, wo_b) pvd_pool_k6: 4 DP * 2 seq/mb * 16 accum * 8 win = 1024 blocks/step.
    exec "$TORCHRUN" --standalone --nproc_per_node=8 \
      "$SCRIPT_DIR/train_stage2_onepass_solospec.py" \
      --model-dir "$MODEL_DIR" \
      --corpus-path "$CORPUS_DIR" \
      --output-dir "$RUNS_DIR/stage2a_onepass_w16_compact_r256_dp4tp2" \
      --tp-size 2 --lora-target-set compact_mla --lora-rank 256 --lora-alpha 512 \
      --block-len 8 --passes 3 --windows-per-seq 8 --carry-topk 8 \
      --draft-routing-mode verifier_pool --draft-topk 6 \
      --checkpoint-every 2 \
      --lr 1e-4 --warmup-steps 100 --max-steps 25000 \
      --seqs-per-microbatch 2 --grad-accum-steps 16 --save-steps 500 \
      "$@"
    ;;
  stage2a_wob_dp4tp2)
    # DP4 x TP2 One-Pass W=16 wo_b_only pvd_pool_k6 (zero extra TP4 AllReduce): 4 DP * 2 seq/mb * 16 accum * 8 win = 1024 blocks/step.
    exec "$TORCHRUN" --standalone --nproc_per_node=8 \
      "$SCRIPT_DIR/train_stage2_onepass_solospec.py" \
      --model-dir "$MODEL_DIR" \
      --corpus-path "$CORPUS_DIR" \
      --output-dir "$RUNS_DIR/stage2a_onepass_w16_wob_r256_dp4tp2" \
      --tp-size 2 --lora-target-set wo_b_only --lora-rank 256 --lora-alpha 512 \
      --block-len 8 --passes 3 --windows-per-seq 8 --carry-topk 8 \
      --draft-routing-mode verifier_pool --draft-topk 6 \
      --checkpoint-every 2 \
      --lr 1e-4 --warmup-steps 100 --max-steps 25000 \
      --seqs-per-microbatch 2 --grad-accum-steps 16 --save-steps 500 \
      "$@"
    ;;
  stage2a_dp2tp4_nockpt)
    # DP2 x TP4 (~74 GiB/GPU weights, ~195 GiB/GPU free) zero-checkpointing One-Pass W=16 pvd_pool_k6:
    # 2 DP * 4 seq/mb * 16 accum * 8 win = 1024 blocks/step.
    exec "$TORCHRUN" --standalone --nproc_per_node=8 \
      "$SCRIPT_DIR/train_stage2_onepass_solospec.py" \
      --model-dir "$MODEL_DIR" \
      --corpus-path "$CORPUS_DIR" \
      --output-dir "$RUNS_DIR/stage2a_onepass_w16_r256_dp2tp4" \
      --tp-size 4 --lora-target-set full_mla --lora-rank 256 --lora-alpha 512 \
      --block-len 8 --passes 3 --windows-per-seq 8 --carry-topk 8 \
      --draft-routing-mode verifier_pool --draft-topk 6 \
      --checkpoint-every 0 \
      --lr 1e-4 --warmup-steps 100 --max-steps 25000 \
      --seqs-per-microbatch 4 --grad-accum-steps 16 --save-steps 500 \
      "$@"
    ;;
  stage2_svd)
    STAGE2_SRC="${STAGE2_DIR:-$RUNS_DIR/stage2a_onepass_w16_r256_dp4tp2/final}"
    if [[ ! -d "$STAGE2_SRC" && -d "$RUNS_DIR/stage2a_onepass_w16_r256_dp2tp4/final" ]]; then
      STAGE2_SRC="$RUNS_DIR/stage2a_onepass_w16_r256_dp2tp4/final"
    fi
    exec "$PYTHON" "$SCRIPT_DIR/compress_lora_svd.py" \
      --input-dir "$STAGE2_SRC" \
      --output-dir "$RUNS_DIR/stage2a_onepass_w16_r128_svd" \
      --r-dst 128 --alpha-dst 256 \
      "$@"
    ;;
  stage2_polish)
    # DP4 x TP2 1500-step r=128 cosine polish (W=16 pvd_pool_k6, 1024 blocks/step).
    exec "$TORCHRUN" --standalone --nproc_per_node=8 \
      "$SCRIPT_DIR/train_stage2_onepass_solospec.py" \
      --model-dir "$MODEL_DIR" \
      --corpus-path "$CORPUS_DIR" \
      --output-dir "$RUNS_DIR/stage2a_onepass_w16_r128_polished" \
      --init-adapter "$RUNS_DIR/stage2a_onepass_w16_r128_svd" \
      --tp-size 2 --lora-target-set full_mla --lora-rank 128 --lora-alpha 256 \
      --block-len 8 --passes 3 --windows-per-seq 8 --carry-topk 8 \
      --draft-routing-mode verifier_pool --draft-topk 6 \
      --checkpoint-every 2 \
      --lr 2e-5 --warmup-steps 50 --max-steps 1500 \
      --seqs-per-microbatch 2 --grad-accum-steps 16 --save-steps 500 \
      "$@"
    ;;
  litetree_record_dp4tp2)
    # DP4 x TP2 Gumbel-max sample-and-match tree step recording (T=1.0, top_p=1.0, n_nodes=8 for W=16).
    exec "$TORCHRUN" --standalone --nproc_per_node=8 \
      "$SCRIPT_DIR/train_litetree_hybrid.py" \
      --mode record \
      --model-dir "$MODEL_DIR" \
      --corpus-path "$CORPUS_DIR" \
      --adapter-dir "$RUNS_DIR/stage2a_onepass_w16_r128_polished/final" \
      --output-dir "$SHM_DIR/litetree_steps" \
      --tp-size 2 --drafter-kind stage2_onepass \
      --lora-target-set full_mla --lora-rank 128 --lora-alpha 256 \
      --n-nodes 8 --candidates 20 --stock-candidates 6 \
      --draft-routing-mode verifier_pool --draft-topk 6 \
      --temperature 1.0 --top-p 1.0 --max-prompts 512 --max-new-tokens 64 \
      "$@"
    ;;
  litetree_train)
    exec "$PYTHON" "$SCRIPT_DIR/train_litetree_hybrid.py" \
      --mode train \
      --data "$SHM_DIR/litetree_steps" \
      --output-dir "$RUNS_DIR/stage2a_onepass_w16_r128_polished/final" \
      --n-nodes 8 --candidates 20 --stock-candidates 6 \
      --rank 512 --mlp-dim 512 --hidden-features 32 \
      --lr 3e-4 --lr-wide 6e-5 --weight-decay 0.03 --warmup 500 \
      --batch-size 256 --epochs 90 --patience 30 \
      "$@"
    ;;
  bench_speed)
    exec "$PYTHON" "$SCRIPT_DIR/bench_b300_train_step.py" \
      --sweep-driver \
      --torchrun "$TORCHRUN" \
      "$@"
    ;;
  *)
    cat >&2 <<'EOF'
Usage: ./launch_b300_training.sh <stage> [extra args]

Stages:
  stage1_capture_dp4tp2   DP4 x TP2 batched tap capture into /dev/shm
  stage1_cached_dp8       DP8 x TP1 mmap /dev/shm taps (512 blocks/step)
  stage1_live_dp4tp2      DP4 x TP2 live backbone + mtp.0..2 + GlobalKVTap (512 blocks/step)
  stage1_merge            Merge Stage 1 LoRA deltas into mtp.0..2 FP8
  stage2a_dp4tp2          DP4 x TP2 One-Pass W=16 full_mla pvd_pool_k6, ckpt_every=2 (1024 blocks/step)
  stage2a_compact_dp4tp2  DP4 x TP2 One-Pass W=16 compact_mla pvd_pool_k6, ckpt_every=2 (1024 blocks/step)
  stage2a_wob_dp4tp2      DP4 x TP2 One-Pass W=16 wo_b_only pvd_pool_k6, ckpt_every=2 (1024 blocks/step)
  stage2a_dp2tp4_nockpt   DP2 x TP4 One-Pass W=16 pvd_pool_k6, ckpt_every=0 (1024 blocks/step)
  stage2_svd              Exact QR-SVD r=256 -> r=128 + PR #432 export
  stage2_polish           DP4 x TP2 r=128 cosine polish (W=16 pvd_pool_k6, 1024 blocks/step)
  litetree_record_dp4tp2  DP4 x TP2 Gumbel-max tree step recording (T=1.0, top_p=1.0)
  litetree_train          TreeHead SWA training + PR #432 export
  bench_speed             30-second SM103 kernel + DP4xTP2 vs DP2xTP4 throughput benchmark
EOF
    exit 2
    ;;
esac
