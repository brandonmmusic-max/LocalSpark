#!/usr/bin/env bash
# End-to-end crash-safe, resumable 8x H100 orchestration script for DeepSeek-V4.1-Flash-1214
# LocalSpark v4 (surgical L36_widen8 capture, Stage-0 PCA+NoPE-decoder warm-start, 4-arm Stage 1A,
# gated Stage 1B-FFN with automatic rollback, Flare 1x32 MXFP8 merge, LiteTree, and dual T=1.0 eval).
#
# Strictly isolated inside WORK_DIR (default: ./work_localspark_v4).
# Re-running resumes cleanly from the last completed phase stamp under ${WORK_DIR}/state/.

set -euo pipefail

# ---------------------------------------------------------------------------
# Strict Isolation & Directory Layout
# ---------------------------------------------------------------------------
WORK_DIR="${WORK_DIR:-./work_localspark_v4}"
SCRIPT_DIR="${SCRIPT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
STATE_DIR="${WORK_DIR}/state"
LOGS_DIR="${WORK_DIR}/logs"
CORPUS_OUT_DIR="${WORK_DIR}/corpus_v4"
TAPS_TRAIN_DIR="${WORK_DIR}/taps_train_widen8"
TAPS_VAL_DIR="${WORK_DIR}/taps_val_widen8"
STAGE0_DIR="${WORK_DIR}/stage0_init"
RUNS_DIR="${WORK_DIR}/runs"
SCRY_PROBE_DIR="${RUNS_DIR}/scry_probe"
MERGED_DIR="${RUNS_DIR}/v4_mtp_merged"
LT_STEPS_DIR="${WORK_DIR}/litetree_steps_v4"
V4_LITETREE_DIR="${MERGED_DIR}/litetree"
EVAL_DIR="${RUNS_DIR}/eval_v4"

# Read-only input paths (matching staged H100 layout under ${WORK_DIR}, overridable via env vars).
MODEL_DIR="${MODEL_DIR:-${WORK_DIR}/models/DeepSeek-V4.1-Flash-1214}"
BASE_MTP_MERGED="${BASE_MTP_MERGED:-${WORK_DIR}/checkpoints/v31_mtp_merged}"
V31_LITETREE_DIR="${V31_LITETREE_DIR:-${BASE_MTP_MERGED}/litetree}"
DATASET_BASE_DIR="${DATASET_BASE_DIR:-${WORK_DIR}/data/cleaned_base_corpus}"
DATASET_DELTA_DIR="${DATASET_DELTA_DIR:-${WORK_DIR}/data/delta_corpus_v3}"
EVAL_210_PATH="${EVAL_210_PATH:-${WORK_DIR}/data/eval_210.jsonl}"
EVAL_60_PATH="${EVAL_60_PATH:-${WORK_DIR}/data/eval_60_stratified.jsonl}"
SCRY_EVAL_PATH="${SCRY_EVAL_PATH:-${WORK_DIR}/data/scry_eval_sequences.json}"
TEACHER_CAPTURE_PATH="${TEACHER_CAPTURE_PATH:-${WORK_DIR}/data/teacher_capture.pt}"
TRAIN_PROMPTS_PATH="${TRAIN_PROMPTS_PATH:-${WORK_DIR}/data/train_prompts.jsonl}"

# ---------------------------------------------------------------------------
# Configurable Hyperparameters (v4 Production Defaults)
# ---------------------------------------------------------------------------
RUN_SEED="${RUN_SEED:-20261219}"
EVAL_SEED="${EVAL_SEED:-20261214}"
MAX_CAPTURE_SEQ_LEN="${MAX_CAPTURE_SEQ_LEN:-49152}"
MAX_ONLINE_SEQ_LEN="${MAX_ONLINE_SEQ_LEN:-53248}"

# Phase 2 capture
CAPTURE_TP="${CAPTURE_TP:-8}"
CAPTURE_SHARD_SEQS="${CAPTURE_SHARD_SEQS:-64}"
CAPTURE_RESERVOIR_SIZE="${CAPTURE_RESERVOIR_SIZE:-4000000}"
CAPTURE_ALIGN_WINDOWS="${CAPTURE_ALIGN_WINDOWS:-4096}"
CAPTURE_COPY_HIT_FRAC="${CAPTURE_COPY_HIT_FRAC:-0.5}"

# Phase 3 Stage-0 warm-start
STAGE0_VDEC_STEPS="${STAGE0_VDEC_STEPS:-2000}"
STAGE0_VDEC_BS="${STAGE0_VDEC_BS:-2048}"
STAGE0_VDEC_LR="${STAGE0_VDEC_LR:-3e-3}"
STAGE0_VDEC_MIN_LR="${STAGE0_VDEC_MIN_LR:-1e-4}"
STAGE0_VDEC_WD="${STAGE0_VDEC_WD:-0.01}"
STAGE0_RIDGE_LAMBDA="${STAGE0_RIDGE_LAMBDA:-500.0}"
STAGE0_HEAD_GATE_INIT="${STAGE0_HEAD_GATE_INIT:-0.15}"
STAGE0_SINK_BOOST="${STAGE0_SINK_BOOST:-2.5}"

# Phase 4 Stage-1A (DP=8, 4 arms)
STAGE1A_STEPS="${STAGE1A_STEPS:-1200}"
STAGE1A_FREEZE_QO_STEPS="${STAGE1A_FREEZE_QO_STEPS:-400}"
STAGE1A_SEQS_PER_MB="${STAGE1A_SEQS_PER_MB:-32}"
STAGE1A_GRAD_ACCUM="${STAGE1A_GRAD_ACCUM:-2}"
STAGE1A_VAL_EVERY="${STAGE1A_VAL_EVERY:-100}"
STAGE1A_VAL_MAX_WINDOWS="${STAGE1A_VAL_MAX_WINDOWS:-4096}"
STAGE1A_EMA_DECAY="${STAGE1A_EMA_DECAY:-0.995}"
STAGE1A_INNER_DROPOUT="${STAGE1A_INNER_DROPOUT:-0.15}"
STAGE1A_TAP_DROPOUT="${STAGE1A_TAP_DROPOUT:-0.10}"
STAGE1_TAP_MAX_LAG="${STAGE1_TAP_MAX_LAG:-4}"
STAGE1A_LONG_MIN_LEN="${STAGE1A_LONG_MIN_LEN:-8192}"
STAGE1A_TARGET_LONG_FRAC="${STAGE1A_TARGET_LONG_FRAC:-0.50}"
STAGE1A_ATTN_DISTILL_START="${STAGE1A_ATTN_DISTILL_START:-0.25}"
STAGE1A_ATTN_DISTILL_END="${STAGE1A_ATTN_DISTILL_END:-0.0}"
STAGE1A_ATTN_DISTILL_ANNEAL="${STAGE1A_ATTN_DISTILL_ANNEAL:-800}"
STAGE1A_SHORT_TOL="${STAGE1A_SHORT_TOL:-0.005}"

# Phase 5 Stage-1B (1B-FFN, DP=8, 500 steps + HARD rollback gate)
STAGE1B_STEPS="${STAGE1B_STEPS:-500}"
STAGE1B_LR="${STAGE1B_LR:-1.5e-5}"
STAGE1B_LK_ETA="${STAGE1B_LK_ETA:-0.5}"
STAGE1B_BETA_BASE="${STAGE1B_BETA_BASE:-0.75}"
STAGE1B_ROUTER_KL="${STAGE1B_ROUTER_KL:-0.02}"
STAGE1B_SHORT_TOL="${STAGE1B_SHORT_TOL:-0.005}"
STAGE1B_LONG_MIN_GAIN="${STAGE1B_LONG_MIN_GAIN:-0.015}"

# Phase 6 merge
MERGE_BLOCK_LEN="${MERGE_BLOCK_LEN:-7}"

# Phase 7 LiteTree
LITETREE_TP="${LITETREE_TP:-8}"
LITETREE_NUM_PROMPTS="${LITETREE_NUM_PROMPTS:-1024}"
LITETREE_RECORD_BATCH_SIZE="${LITETREE_RECORD_BATCH_SIZE:-16}"
LITETREE_MAX_NEW="${LITETREE_MAX_NEW:-256}"
LITETREE_N_NODES="${LITETREE_N_NODES:-8}"
LITETREE_PARENT_MIX_K="${LITETREE_PARENT_MIX_K:-1}"
LITETREE_EPOCHS="${LITETREE_EPOCHS:-15}"
LITETREE_PATIENCE="${LITETREE_PATIENCE:-10}"
LITETREE_LR="${LITETREE_LR:-1e-4}"
LITETREE_LR_WIDE="${LITETREE_LR_WIDE:-2e-5}"
LITETREE_WD="${LITETREE_WD:-0.05}"
LITETREE_HIDDEN_DROPOUT="${LITETREE_HIDDEN_DROPOUT:-0.25}"
LITETREE_WARMUP_STEPS="${LITETREE_WARMUP_STEPS:-200}"
LITETREE_EMA_DECAY="${LITETREE_EMA_DECAY:-0.995}"

# Phase 8 Eval
EVAL_TP="${EVAL_TP:-8}"
EVAL_MAX_NEW="${EVAL_MAX_NEW:-256}"
EVAL_TEMPERATURE="${EVAL_TEMPERATURE:-1.0}"

# Skip GPU idle check only if explicitly overridden for debugging.
SKIP_GPU_IDLE_CHECK="${SKIP_GPU_IDLE_CHECK:-0}"

mkdir -p \
  "${WORK_DIR}" "${STATE_DIR}" "${LOGS_DIR}" "${CORPUS_OUT_DIR}" \
  "${TAPS_TRAIN_DIR}" "${TAPS_VAL_DIR}" "${STAGE0_DIR}" \
  "${RUNS_DIR}" "${SCRY_PROBE_DIR}" "${MERGED_DIR}" "${LT_STEPS_DIR}" "${EVAL_DIR}"

ulimit -n 65536 2>/dev/null || true

# ---------------------------------------------------------------------------
# Status, Error Reporting, and Summary Helpers
# ---------------------------------------------------------------------------
CURRENT_PHASE="init"
CURRENT_LOG="${LOGS_DIR}/pipeline.log"

write_status() {
  local state="$1"
  local phase="$2"
  local detail="$3"
  local free_gb
  free_gb=$(df -BG --output=avail "${WORK_DIR}" 2>/dev/null | tail -n 1 | tr -dc '0-9' || echo 0)
  local gpu_summary
  gpu_summary=$(nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader 2>/dev/null | tr '\n' ';' || echo "unknown")
  python3 - "${WORK_DIR}/STATUS.json" "${state}" "${phase}" "${detail}" "${WORK_DIR}" "${free_gb}" "${gpu_summary}" <<'PY'
import json, sys, time
from pathlib import Path
out, state, phase, detail, work_dir, free_gb, gpu_summary = sys.argv[1:8]
payload = {
    "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "updated_epoch": time.time(),
    "state": state,
    "phase": phase,
    "detail": detail,
    "work_dir": work_dir,
    "free_nvme_gb": int(free_gb or 0),
    "gpu_summary": gpu_summary,
}
p = Path(out)
tmp = p.with_suffix(".json.tmp")
tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
tmp.replace(p)
PY
}

dump_error_report() {
  local phase="$1"
  local rc="$2"
  local log_file="$3"
  {
    echo "=== LOCALSPARK V4 ERROR REPORT ($(date -u +%Y-%m-%dT%H:%M:%SZ)) ==="
    echo "PHASE=${phase} RC=${rc} WORK_DIR=${WORK_DIR}"
    echo "--- df -h ---"
    df -h "${WORK_DIR}" / || true
    echo "--- nvidia-smi ---"
    nvidia-smi || true
    echo "--- tail -n 120 ${log_file} ---"
    tail -n 120 "${log_file}" 2>/dev/null || true
  } > "${LOGS_DIR}/error_report.txt"
  write_status "FAILED" "${phase}" "Failed with rc=${rc}; see logs/error_report.txt"
}

trap 'rc=$?; if (( rc != 0 )); then dump_error_report "${CURRENT_PHASE:-unknown}" "${rc}" "${CURRENT_LOG:-${LOGS_DIR}/pipeline.log}"; fi' EXIT

exec > >(tee -a "${LOGS_DIR}/pipeline.log") 2>&1
echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] === STARTING LOCALSPARK V4 PIPELINE (WORK_DIR=${WORK_DIR}) ==="

# ---------------------------------------------------------------------------
# Phase 0: Preflight Hardware, Clean-GPU Guard, and Python Environment Check
# ---------------------------------------------------------------------------
CURRENT_PHASE="phase_00_preflight"
CURRENT_LOG="${LOGS_DIR}/phase_00_preflight.log"
write_status "RUNNING" "${CURRENT_PHASE}" "Checking 8x H100 idle GPUs and Python runtime"

GPU_COUNT=$(nvidia-smi -L | wc -l | tr -dc '0-9')
GPU_NAME=$(nvidia-smi -i 0 --query-gpu=name --format=csv,noheader)
GPU_VRAM_MIB=$(nvidia-smi -i 0 --query-gpu=memory.total --format=csv,noheader,nounits | tr -dc '0-9')
echo "[preflight] Detected ${GPU_COUNT}x ${GPU_NAME} (${GPU_VRAM_MIB} MiB/GPU)"

if (( GPU_COUNT != 8 )); then
  echo "FATAL: Expected 8 GPUs, found ${GPU_COUNT}" >&2
  exit 10
fi

if [[ "${SKIP_GPU_IDLE_CHECK}" != "1" ]]; then
  BUSY_PROCS=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | sed '/^\s*$/d' || true)
  if [[ -n "${BUSY_PROCS}" ]]; then
    echo "FATAL: Active GPU compute processes detected before launch: ${BUSY_PROCS}" >&2
    nvidia-smi >&2 || true
    exit 11
  fi
  MAX_USED_MIB=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk 'BEGIN{m=0} {if($1+0>m) m=$1+0} END{print m}')
  if (( MAX_USED_MIB > 100 )); then
    echo "FATAL: GPU memory already in use (${MAX_USED_MIB} MiB > 100 MiB threshold); refusing to collide." >&2
    nvidia-smi >&2 || true
    exit 11
  fi
  echo "[preflight] Confirmed all 8 GPUs idle (max_mem_used=${MAX_USED_MIB} MiB, 0 compute procs)."
fi

# Resolve Python interpreter: prefer explicit PYTHON_BIN, else isolated WORK_DIR/venv,
# else create a clean WORK_DIR/venv.
select_python() {
  local cand
  for cand in \
    "${PYTHON_BIN:-}" \
    "${WORK_DIR}/venv/bin/python" \
    ; do
    if [[ -n "${cand}" && -x "${cand}" ]]; then
      if "${cand}" -c "import torch, safetensors, transformers, numpy; assert torch.cuda.is_available() and hasattr(torch, 'float8_e4m3fn')" >/dev/null 2>&1; then
        echo "${cand}"
        return 0
      fi
    fi
  done
  return 1
}

if PY="$(select_python)"; then
  echo "[preflight] Using verified Python environment: ${PY}"
else
  echo "[preflight] Creating isolated venv under ${WORK_DIR}/venv..."
  python3 -m venv --system-site-packages "${WORK_DIR}/venv"
  PY="${WORK_DIR}/venv/bin/python"
  "${PY}" -m pip install --upgrade pip >/dev/null 2>&1 || true
  if ! "${PY}" -c "import torch; assert torch.cuda.is_available() and hasattr(torch, 'float8_e4m3fn')" 2>/dev/null; then
    "${PY}" -m pip install --upgrade torch torchvision triton
  fi
  "${PY}" -m pip install --upgrade safetensors huggingface_hub hf_transfer transformers einops "numpy>=1.26,<2" tqdm sentencepiece protobuf
  echo "[preflight] Bootstrapped clean Python environment: ${PY}"
fi

"${PY}" -c "import torch, safetensors, transformers, numpy as np; print('[preflight] ENV OK:', torch.__version__, 'cuda=', torch.cuda.is_available(), 'gpus=', torch.cuda.device_count(), 'fp8=', hasattr(torch, 'float8_e4m3fn'), 'e8m0=', hasattr(torch, 'float8_e8m0fnu'))"

TORCHRUN=("${PY}" -m torch.distributed.run)
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export DSV41_DEQUANT_CHUNK_N="16384"
export OMP_NUM_THREADS="16"
export NCCL_DEBUG="WARN"
export TORCH_NCCL_ASYNC_ERROR_HANDLING="1"
export HF_HOME="${WORK_DIR}/hf_cache"
export HF_HUB_ENABLE_HF_TRANSFER="1"
export PYTHONPATH="${SCRIPT_DIR}:${PYTHONPATH:-}"
export DSV41_INFERENCE_DIR="${MODEL_DIR}/inference"

# Verify ALL required inputs exist before spending GPU time (never silently skip decontamination).
for req_path in \
  "${SCRIPT_DIR}/dsv41_core.py" \
  "${SCRIPT_DIR}/eval_scry_probe_v4.py" \
  "${MODEL_DIR}/config.json" \
  "${BASE_MTP_MERGED}" \
  "${DATASET_BASE_DIR}" \
  "${DATASET_DELTA_DIR}" \
  "${EVAL_210_PATH}" \
  "${EVAL_60_PATH}" \
  "${SCRY_EVAL_PATH}"; do
  if [[ ! -e "${req_path}" ]]; then
    echo "FATAL: Required input missing: ${req_path}" >&2
    exit 12
  fi
done
if [[ ! -f "${TEACHER_CAPTURE_PATH}" ]]; then
  echo "[preflight] WARNING: ${TEACHER_CAPTURE_PATH} not found; fast Scry-Index probe eval will be skipped." >&2
fi

# ---------------------------------------------------------------------------
# Phase 1: Build Disjoint v4 Surgical Corpus (CPU, ~45s)
# ---------------------------------------------------------------------------
CURRENT_PHASE="phase_01_corpus"
CURRENT_LOG="${LOGS_DIR}/phase_01_corpus.log"

if [[ ! -f "${STATE_DIR}/phase_01_corpus.ok" ]]; then
  write_status "RUNNING" "${CURRENT_PHASE}" "Building disjoint v4 surgical train/val/eval_long_copy_16 corpus"
  CORPUS_ARGS=(
    --base-dir "${DATASET_BASE_DIR}"
    --delta-dir "${DATASET_DELTA_DIR}"
    --out-dir "${CORPUS_OUT_DIR}"
    --eval-210 "${EVAL_210_PATH}"
    --eval-60 "${EVAL_60_PATH}"
    --scry-eval "${SCRY_EVAL_PATH}"
    --max-seq-len "${MAX_CAPTURE_SEQ_LEN}"
    --seed "${RUN_SEED}"
  )
  CUDA_VISIBLE_DEVICES="" "${PY}" "${SCRIPT_DIR}/build_v4_surgical_corpus.py" "${CORPUS_ARGS[@]}" > "${CURRENT_LOG}" 2>&1
  touch "${STATE_DIR}/phase_01_corpus.ok"
fi
echo "[phase_01_corpus] DONE -> ${CORPUS_OUT_DIR}"

TRAIN_JSONL="${CORPUS_OUT_DIR}/train/train_v4.jsonl"
VAL_JSONL="${CORPUS_OUT_DIR}/val/val_v4.jsonl"
EVAL_LONG16_JSONL="${CORPUS_OUT_DIR}/eval_long_copy_16.jsonl"

# ---------------------------------------------------------------------------
# Phase 2: Surgical TP=8 DP=1 Capture (L36_widen8 + Reservoir + L37 PCA/Align + Top-32 Attn)
# ---------------------------------------------------------------------------
CURRENT_PHASE="phase_02_capture_train"
CURRENT_LOG="${LOGS_DIR}/phase_02_capture_train.log"

if [[ ! -f "${STATE_DIR}/phase_02_capture_train.ok" ]]; then
  write_status "RUNNING" "${CURRENT_PHASE}" "Capturing surgical train taps (TP=${CAPTURE_TP}, L36_widen8, Stage-0 artifacts, L37 top-32 attn)"
  "${TORCHRUN[@]}" --standalone --nproc_per_node="${CAPTURE_TP}" \
    "${SCRIPT_DIR}/train_stage1_solodspark.py" \
    --mode capture_taps \
    --tp-size "${CAPTURE_TP}" \
    --model-dir "${MODEL_DIR}" \
    --corpus-path "${TRAIN_JSONL}" \
    --taps-dir "${TAPS_TRAIN_DIR}" \
    --output-dir "${TAPS_TRAIN_DIR}" \
    --max-seq-len "${MAX_CAPTURE_SEQ_LEN}" \
    --block-len 8 \
    --passes 1 \
    --seqs-per-microbatch 8 \
    --capture-topk 0 \
    --capture-dtype fp8 \
    --capture-shard-seqs "${CAPTURE_SHARD_SEQS}" \
    --capture-windows-short 10 \
    --capture-windows-tool 20 \
    --capture-windows-long 64 \
    --capture-long-threshold 8192 \
    --enable-global-kv-tap \
    --global-kv-index-policy L36_widen8 \
    --capture-copy-hit-frac "${CAPTURE_COPY_HIT_FRAC}" \
    --capture-copy-hit-min-len 8192 \
    --capture-copy-hit-min-stride 8 \
    --capture-v4-stage0-artifacts \
    --capture-l37-attn-targets \
    --capture-reservoir-size "${CAPTURE_RESERVOIR_SIZE}" \
    --capture-align-windows "${CAPTURE_ALIGN_WINDOWS}" \
    --seed "${RUN_SEED}" \
    > "${CURRENT_LOG}" 2>&1
  # Verify all 3 Stage-0 artifacts + L37 heads exist before stamping.
  for req_art in l37_selected_heads.json l20_nope_reservoir.pt l37_q_cov.pt stage0_align_subset.pt; do
    if [[ ! -f "${TAPS_TRAIN_DIR}/${req_art}" ]]; then
      echo "FATAL: Missing Stage-0 artifact after train capture: ${TAPS_TRAIN_DIR}/${req_art}" >&2
      exit 21
    fi
  done
  touch "${STATE_DIR}/phase_02_capture_train.ok"
fi
echo "[phase_02_capture_train] DONE -> ${TAPS_TRAIN_DIR}"

CURRENT_PHASE="phase_02b_capture_val"
CURRENT_LOG="${LOGS_DIR}/phase_02b_capture_val.log"

if [[ ! -f "${STATE_DIR}/phase_02b_capture_val.ok" ]]; then
  write_status "RUNNING" "${CURRENT_PHASE}" "Capturing disjoint validation taps (TP=${CAPTURE_TP}, L36_widen8, reusing train L37 heads)"
  "${TORCHRUN[@]}" --standalone --nproc_per_node="${CAPTURE_TP}" \
    "${SCRIPT_DIR}/train_stage1_solodspark.py" \
    --mode capture_taps \
    --tp-size "${CAPTURE_TP}" \
    --model-dir "${MODEL_DIR}" \
    --corpus-path "${VAL_JSONL}" \
    --taps-dir "${TAPS_VAL_DIR}" \
    --output-dir "${TAPS_VAL_DIR}" \
    --max-seq-len "${MAX_CAPTURE_SEQ_LEN}" \
    --block-len 8 \
    --passes 1 \
    --seqs-per-microbatch 8 \
    --capture-topk 0 \
    --capture-dtype fp8 \
    --capture-shard-seqs "${CAPTURE_SHARD_SEQS}" \
    --capture-windows-short 10 \
    --capture-windows-tool 20 \
    --capture-windows-long 64 \
    --capture-long-threshold 8192 \
    --enable-global-kv-tap \
    --global-kv-index-policy L36_widen8 \
    --capture-copy-hit-frac "${CAPTURE_COPY_HIT_FRAC}" \
    --capture-copy-hit-min-len 8192 \
    --capture-copy-hit-min-stride 8 \
    --l37-heads-json "${TAPS_TRAIN_DIR}/l37_selected_heads.json" \
    --no-capture-v4-stage0-artifacts \
    --capture-l37-attn-targets \
    --seed "$((RUN_SEED + 101))" \
    > "${CURRENT_LOG}" 2>&1
  touch "${STATE_DIR}/phase_02b_capture_val.ok"
fi
echo "[phase_02b_capture_val] DONE -> ${TAPS_VAL_DIR}"

# ---------------------------------------------------------------------------
# Phase 3: Stage 0 Warm-Start (1x H100, ~3 min -> pre_mtp2_ffn & pre_mtp1_ffn)
# ---------------------------------------------------------------------------
CURRENT_PHASE="phase_03_stage0"
CURRENT_LOG="${LOGS_DIR}/phase_03_stage0.log"

if [[ ! -f "${STATE_DIR}/phase_03_stage0.ok" ]]; then
  write_status "RUNNING" "${CURRENT_PHASE}" "Running Stage-0 PCA + NoPE decoder + ridge warm-start for P2 and P1"
  CUDA_VISIBLE_DEVICES=0 "${PY}" "${SCRIPT_DIR}/stage0_init_globalkvtap_v4.py" \
    --model-dir "${MODEL_DIR}" \
    --base-mtp-merged "${BASE_MTP_MERGED}" \
    --taps-dir "${TAPS_TRAIN_DIR}" \
    --l37-q-cov "${TAPS_TRAIN_DIR}/l37_q_cov.pt" \
    --l20-reservoir "${TAPS_TRAIN_DIR}/l20_nope_reservoir.pt" \
    --align-subset "${TAPS_TRAIN_DIR}/stage0_align_subset.pt" \
    --output-dir "${STAGE0_DIR}" \
    --placements pre_mtp2_ffn,pre_mtp1_ffn \
    --vdec-steps "${STAGE0_VDEC_STEPS}" \
    --vdec-batch-size "${STAGE0_VDEC_BS}" \
    --vdec-lr "${STAGE0_VDEC_LR}" \
    --vdec-min-lr "${STAGE0_VDEC_MIN_LR}" \
    --vdec-wd "${STAGE0_VDEC_WD}" \
    --ridge-lambda "${STAGE0_RIDGE_LAMBDA}" \
    --head-gate-init "${STAGE0_HEAD_GATE_INIT}" \
    --sink-boost "${STAGE0_SINK_BOOST}" \
    --seed "${RUN_SEED}" \
    --device cuda:0 \
    > "${CURRENT_LOG}" 2>&1
  for req_init in stage0_init_pre_mtp2_ffn.pt stage0_init_pre_mtp1_ffn.pt stage0_summary.json; do
    if [[ ! -f "${STAGE0_DIR}/${req_init}" ]]; then
      echo "FATAL: Missing Stage-0 output: ${STAGE0_DIR}/${req_init}" >&2
      exit 31
    fi
  done
  touch "${STATE_DIR}/phase_03_stage0.ok"
fi
echo "[phase_03_stage0] DONE -> ${STAGE0_DIR}"

# ---------------------------------------------------------------------------
# Phase 4: Stage 1A (v3.1 no_tap val baseline + 4 DP=8 Arms + Automated Selector)
# ---------------------------------------------------------------------------
BASELINE_VAL_DIR="${RUNS_DIR}/baseline_v31_notap"
CURRENT_PHASE="phase_04a_v31_notap_val"
CURRENT_LOG="${LOGS_DIR}/phase_04a_v31_notap_val.log"

if [[ ! -f "${STATE_DIR}/phase_04a_v31_notap_val.ok" ]]; then
  write_status "RUNNING" "${CURRENT_PHASE}" "Measuring v3.1 no_tap baseline on disjoint val_v4_surgical shards"
  "${TORCHRUN[@]}" --standalone --nproc_per_node=8 \
    "${SCRIPT_DIR}/train_stage1_solodspark.py" \
    --mode train_cached_dp \
    --tp-size 1 \
    --model-dir "${MODEL_DIR}" \
    --base-mtp-merged "${BASE_MTP_MERGED}" \
    --taps-dir "${TAPS_TRAIN_DIR}" \
    --val-taps-dir "${TAPS_VAL_DIR}" \
    --output-dir "${BASELINE_VAL_DIR}" \
    --train-mode tap_only \
    --no-enable-global-kv-tap \
    --loss-type forward_kl \
    --temperature 1.0 \
    --serving-parity-quantizers \
    --long-ctx-min-len "${STAGE1A_LONG_MIN_LEN}" \
    --val-short-max-len "${STAGE1A_LONG_MIN_LEN}" \
    --val-long-min-len "${STAGE1A_LONG_MIN_LEN}" \
    --val-max-windows "${STAGE1A_VAL_MAX_WINDOWS}" \
    --seqs-per-microbatch "${STAGE1A_SEQS_PER_MB}" \
    --max-steps 0 \
    --seed "${RUN_SEED}" \
    > "${CURRENT_LOG}" 2>&1
  touch "${STATE_DIR}/phase_04a_v31_notap_val.ok"
fi
echo "[phase_04a_v31_notap_val] DONE -> ${BASELINE_VAL_DIR}/val_step0.json"

run_scry_probe() {
  local tag="$1"
  local mode="$2"       # "notap" or "stage1"
  local ckpt_dir="$3"   # empty for notap
  local placement="$4"  # empty for notap
  local out_json="${SCRY_PROBE_DIR}/${tag}.json"
  local stamp="${STATE_DIR}/scry_probe_${tag}.ok"

  if [[ ! -f "${TEACHER_CAPTURE_PATH}" ]]; then
    echo "[scry_probe_${tag}] Skipping (no teacher_capture.pt at ${TEACHER_CAPTURE_PATH})"
    return 0
  fi
  if [[ -f "${stamp}" && -f "${out_json}" ]]; then
    echo "[scry_probe_${tag}] Already complete -> ${out_json}"
    return 0
  fi

  CURRENT_PHASE="scry_probe_${tag}"
  CURRENT_LOG="${LOGS_DIR}/scry_probe_${tag}.log"
  write_status "RUNNING" "${CURRENT_PHASE}" "Running fast zero-leakage Scry-Index probe on ${tag}"

  local probe_args=(
    --model-dir "${MODEL_DIR}"
    --base-mtp-merged "${BASE_MTP_MERGED}"
    --teacher-capture "${TEACHER_CAPTURE_PATH}"
    --index-policy L36_widen8
    --device cuda:0
    --output-json "${out_json}"
  )
  if [[ "${mode}" == "notap" ]]; then
    probe_args+=(--no-tap)
  else
    probe_args+=(--stage1-dir "${ckpt_dir}" --use-ema auto)
    if [[ -n "${placement}" ]]; then
      probe_args+=(--tap-placement "${placement}")
    fi
  fi

  CUDA_VISIBLE_DEVICES=0 "${PY}" "${SCRIPT_DIR}/eval_scry_probe_v4.py" "${probe_args[@]}" > "${CURRENT_LOG}" 2>&1
  touch "${stamp}"
  echo "[scry_probe_${tag}] DONE -> ${out_json}"
}

run_scry_probe "v31_notap" "notap" "" ""

run_stage1a_arm() {
  local arm_name="$1"
  local placement="$2"
  local stage0_pt="$3"
  local distill_start="$4"
  local distill_end="$5"
  local distill_anneal="$6"
  local arm_seed="$7"
  local arm_dir="${RUNS_DIR}/${arm_name}"
  local stamp="${STATE_DIR}/phase_04_${arm_name}.ok"

  CURRENT_PHASE="phase_04_${arm_name}"
  CURRENT_LOG="${LOGS_DIR}/phase_04_${arm_name}.log"

  if [[ -f "${stamp}" ]]; then
    echo "[${CURRENT_PHASE}] Already complete -> ${arm_dir}"
    return 0
  fi

  write_status "RUNNING" "${CURRENT_PHASE}" "Training Stage 1A arm ${arm_name} (placement=${placement}, distill=${distill_start}->${distill_end}, steps=${STAGE1A_STEPS})"

  local resume_args=()
  local latest_ckpt=""
  latest_ckpt=$(find "${arm_dir}" -maxdepth 1 -type d -name 'checkpoint-*' 2>/dev/null | sort | tail -n 1 || true)
  if [[ -n "${latest_ckpt}" && -f "${latest_ckpt}/train_state.json" ]]; then
    echo "[${CURRENT_PHASE}] Resuming from ${latest_ckpt}"
    resume_args=(--resume "${latest_ckpt}")
  fi

  "${TORCHRUN[@]}" --standalone --nproc_per_node=8 \
    "${SCRIPT_DIR}/train_stage1_solodspark.py" \
    --mode train_cached_dp \
    --tp-size 1 \
    --model-dir "${MODEL_DIR}" \
    --base-mtp-merged "${BASE_MTP_MERGED}" \
    --taps-dir "${TAPS_TRAIN_DIR}" \
    --val-taps-dir "${TAPS_VAL_DIR}" \
    --output-dir "${arm_dir}" \
    --train-mode tap_only \
    --enable-global-kv-tap \
    --tap-placement "${placement}" \
    --stage0-tap-init "${stage0_pt}" \
    --use-head-gate \
    --no-global-kv-tap-tanh-gate \
    --head-gate-init "${STAGE0_HEAD_GATE_INIT}" \
    --inner-dropout-p "${STAGE1A_INNER_DROPOUT}" \
    --global-kv-tap-dropout-p "${STAGE1A_TAP_DROPOUT}" \
    --global-kv-tap-max-lag "${STAGE1_TAP_MAX_LAG}" \
    --global-kv-index-policy L36_widen8 \
    --long-ctx-min-len "${STAGE1A_LONG_MIN_LEN}" \
    --target-long-frac "${STAGE1A_TARGET_LONG_FRAC}" \
    --loss-type forward_kl \
    --temperature 1.0 \
    --attn-distill-weight-start "${distill_start}" \
    --attn-distill-weight-end "${distill_end}" \
    --attn-distill-anneal-steps "${distill_anneal}" \
    --serving-parity-quantizers \
    --parity-nvfp4-global-kv \
    --freeze-qo-steps "${STAGE1A_FREEZE_QO_STEPS}" \
    --max-steps "${STAGE1A_STEPS}" \
    --seqs-per-microbatch "${STAGE1A_SEQS_PER_MB}" \
    --grad-accum-steps "${STAGE1A_GRAD_ACCUM}" \
    --lr-schedule cosine \
    --warmup-frac 0.05 \
    --min-lr-ratio 0.05 \
    --tap-lr-q 3.0e-4 \
    --tap-lr-q-up 6.0e-5 \
    --tap-lr-q-vec 1.2e-3 \
    --tap-lr-gate 5.0e-3 \
    --tap-lr-o-down 4.5e-5 \
    --tap-lr-o-up 3.0e-5 \
    --tap-grad-clip 1.0 \
    --ema-decay "${STAGE1A_EMA_DECAY}" \
    --val-every "${STAGE1A_VAL_EVERY}" \
    --val-short-max-len "${STAGE1A_LONG_MIN_LEN}" \
    --val-long-min-len "${STAGE1A_LONG_MIN_LEN}" \
    --val-max-windows "${STAGE1A_VAL_MAX_WINDOWS}" \
    --save-steps 400 \
    --log-steps 20 \
    --seed "${arm_seed}" \
    "${resume_args[@]}" \
    >> "${CURRENT_LOG}" 2>&1

  touch "${stamp}"
  echo "[${CURRENT_PHASE}] DONE -> ${arm_dir}"
}

run_stage1a_arm "1A_P2_C1" "pre_mtp2_ffn" "${STAGE0_DIR}/stage0_init_pre_mtp2_ffn.pt" "0.0" "0.0" "0" "$((RUN_SEED + 1))"
run_stage1a_arm "1A_P2_C2" "pre_mtp2_ffn" "${STAGE0_DIR}/stage0_init_pre_mtp2_ffn.pt" "${STAGE1A_ATTN_DISTILL_START}" "${STAGE1A_ATTN_DISTILL_END}" "${STAGE1A_ATTN_DISTILL_ANNEAL}" "$((RUN_SEED + 2))"
run_stage1a_arm "1A_P1_C1" "pre_mtp1_ffn" "${STAGE0_DIR}/stage0_init_pre_mtp1_ffn.pt" "0.0" "0.0" "0" "$((RUN_SEED + 3))"
run_stage1a_arm "1A_P1_C2" "pre_mtp1_ffn" "${STAGE0_DIR}/stage0_init_pre_mtp1_ffn.pt" "${STAGE1A_ATTN_DISTILL_START}" "${STAGE1A_ATTN_DISTILL_END}" "${STAGE1A_ATTN_DISTILL_ANNEAL}" "$((RUN_SEED + 4))"

# Fast zero-leakage Scry-Index probe on every Stage 1A arm (`best_dual`, fallback `final`).
for arm_spec in \
  "1A_P2_C1:pre_mtp2_ffn" \
  "1A_P2_C2:pre_mtp2_ffn" \
  "1A_P1_C1:pre_mtp1_ffn" \
  "1A_P1_C2:pre_mtp1_ffn"; do
  arm_n="${arm_spec%%:*}"
  arm_pl="${arm_spec#*:}"
  arm_ckpt="${RUNS_DIR}/${arm_n}/best_dual"
  if [[ ! -f "${arm_ckpt}/train_state.json" ]]; then
    arm_ckpt="${RUNS_DIR}/${arm_n}/final"
  fi
  run_scry_probe "${arm_n}" "stage1" "${arm_ckpt}" "${arm_pl}"
done

CURRENT_PHASE="phase_04_select_1a"
CURRENT_LOG="${LOGS_DIR}/phase_04_select_1a.log"
S1A_SEL_JSON="${RUNS_DIR}/stage1a_selection.json"

if [[ ! -f "${STATE_DIR}/phase_04_select_1a.ok" ]]; then
  write_status "RUNNING" "${CURRENT_PHASE}" "Selecting best Stage 1A arm (val_short_al >= v31_notap - 0.005, max val_long_al)"
  "${PY}" - "${BASELINE_VAL_DIR}/val_step0.json" "${RUNS_DIR}" "${S1A_SEL_JSON}" "${STAGE1A_SHORT_TOL}" > "${CURRENT_LOG}" 2>&1 <<'PY'
import json, sys
from pathlib import Path

base_path, runs_dir_s, out_path_s, tol_s = sys.argv[1:5]
runs_dir = Path(runs_dir_s)
probe_dir = runs_dir / "scry_probe"
tol = float(tol_s)
base = json.loads(Path(base_path).read_text(encoding="utf-8"))
base_short = float(base["val_short_al"])
base_long = float(base["val_long_al"])
short_floor = base_short - tol

def compact_probe(tag: str):
    p = probe_dir / f"{tag}.json"
    if not p.is_file():
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    return {k: d.get(k) for k in ("b1", "b4", "a4_a6", "b_all", "a_all", "overall")}

arms = [
    ("1A_P2_C1", "pre_mtp2_ffn"),
    ("1A_P2_C2", "pre_mtp2_ffn"),
    ("1A_P1_C1", "pre_mtp1_ffn"),
    ("1A_P1_C2", "pre_mtp1_ffn"),
]
rows = []
for arm, placement in arms:
    ckpt_dir = runs_dir / arm / "best_dual"
    if not (ckpt_dir / "train_state.json").is_file():
        ckpt_dir = runs_dir / arm / "final"
    st = json.loads((ckpt_dir / "train_state.json").read_text(encoding="utf-8"))
    is_ema = bool(st.get("best_dual_is_ema", False))
    vm = (st.get("ema_val_metrics") if is_ema and isinstance(st.get("ema_val_metrics"), dict) else None) or st.get("val_metrics")
    if not isinstance(vm, dict):
        # Fallback: parse last validation line from train_metrics.jsonl
        vm = {}
        mlog = runs_dir / arm / "train_metrics.jsonl"
        if mlog.is_file():
            for line in mlog.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                if "val_short_al" in rec:
                    vm = rec
    s_al = float(vm["val_short_al"])
    l_al = float(vm["val_long_al"])
    eligible = s_al >= short_floor
    rows.append({
        "arm": arm,
        "placement": placement,
        "ckpt_dir": str(ckpt_dir),
        "use_ema": is_ema,
        "step": int(st.get("best_dual_step", st.get("step", 0))),
        "val_short_al": s_al,
        "val_long_al": l_al,
        "val_dual_score": 0.5 * (s_al + l_al),
        "eligible_short_gate": eligible,
        "scry_probe": compact_probe(arm),
    })

elig = [r for r in rows if r["eligible_short_gate"]]
fallback = False
if elig:
    winner = max(elig, key=lambda r: (r["val_long_al"], r["val_short_al"]))
else:
    fallback = True
    winner = max(rows, key=lambda r: (r["val_dual_score"], r["val_long_al"]))

payload = {
    "v31_notap_val_short_al": base_short,
    "v31_notap_val_long_al": base_long,
    "v31_notap_scry_probe": compact_probe("v31_notap"),
    "short_gate_floor": short_floor,
    "fallback_used": fallback,
    "arms": rows,
    "winner": winner,
}
Path(out_path_s).write_text(json.dumps(payload, indent=2), encoding="utf-8")
print(json.dumps(payload, indent=2))
PY
  touch "${STATE_DIR}/phase_04_select_1a.ok"
fi

S1A_WINNER_ARM=$("${PY}" -c "import json; print(json.load(open('${S1A_SEL_JSON}'))['winner']['arm'])")
S1A_WINNER_PL=$("${PY}" -c "import json; print(json.load(open('${S1A_SEL_JSON}'))['winner']['placement'])")
S1A_WINNER_CKPT=$("${PY}" -c "import json; print(json.load(open('${S1A_SEL_JSON}'))['winner']['ckpt_dir'])")
echo "[phase_04_select_1a] WINNER=${S1A_WINNER_ARM} placement=${S1A_WINNER_PL} ckpt=${S1A_WINNER_CKPT}"

# ---------------------------------------------------------------------------
# Phase 5: Stage 1B (1B-FFN, 500 steps on 1A Winner + HARD Automatic Rollback Gate)
# ---------------------------------------------------------------------------
S1B_DIR="${RUNS_DIR}/1B_FFN"
if [[ "${S1A_WINNER_PL}" == "pre_mtp1_ffn" ]]; then
  S1B_TRAIN_MODE="tap_plus_mtp12_ffn"
else
  S1B_TRAIN_MODE="tap_plus_mtp2_ffn"
fi
CURRENT_PHASE="phase_05_stage1b_ffn"
CURRENT_LOG="${LOGS_DIR}/phase_05_stage1b_ffn.log"

if [[ ! -f "${STATE_DIR}/phase_05_stage1b_ffn.ok" ]]; then
  write_status "RUNNING" "${CURRENT_PHASE}" "Training Stage 1B-FFN (${S1B_TRAIN_MODE}, 1x32 QAT, ${STAGE1B_STEPS} steps) from ${S1A_WINNER_ARM}"

  S1B_RESUME_ARGS=()
  S1B_LATEST=$(find "${S1B_DIR}" -maxdepth 1 -type d -name 'checkpoint-*' 2>/dev/null | sort | tail -n 1 || true)
  if [[ -n "${S1B_LATEST}" && -f "${S1B_LATEST}/train_state.json" ]]; then
    echo "[${CURRENT_PHASE}] Resuming from ${S1B_LATEST}"
    S1B_RESUME_ARGS=(--resume "${S1B_LATEST}")
  else
    S1B_RESUME_ARGS=(--init-from-stage1 "${S1A_WINNER_CKPT}")
  fi

  "${TORCHRUN[@]}" --standalone --nproc_per_node=8 \
    "${SCRIPT_DIR}/train_stage1_solodspark.py" \
    --mode train_cached_dp \
    --tp-size 1 \
    --model-dir "${MODEL_DIR}" \
    --base-mtp-merged "${BASE_MTP_MERGED}" \
    --taps-dir "${TAPS_TRAIN_DIR}" \
    --val-taps-dir "${TAPS_VAL_DIR}" \
    --output-dir "${S1B_DIR}" \
    --train-mode "${S1B_TRAIN_MODE}" \
    --fp8-qat \
    --qat-granularity 1x32 \
    --enable-global-kv-tap \
    --tap-placement "${S1A_WINNER_PL}" \
    --use-head-gate \
    --no-global-kv-tap-tanh-gate \
    --head-gate-init "${STAGE0_HEAD_GATE_INIT}" \
    --inner-dropout-p "${STAGE1A_INNER_DROPOUT}" \
    --global-kv-tap-dropout-p "${STAGE1A_TAP_DROPOUT}" \
    --global-kv-tap-max-lag "${STAGE1_TAP_MAX_LAG}" \
    --global-kv-index-policy L36_widen8 \
    --long-ctx-min-len "${STAGE1A_LONG_MIN_LEN}" \
    --target-long-frac "${STAGE1A_TARGET_LONG_FRAC}" \
    --loss-type dpal_lk \
    --lk-eta "${STAGE1B_LK_ETA}" \
    --beta-base "${STAGE1B_BETA_BASE}" \
    --temperature 1.0 \
    --router-kl-weight "${STAGE1B_ROUTER_KL}" \
    --serving-parity-quantizers \
    --parity-nvfp4-global-kv \
    --max-steps "${STAGE1B_STEPS}" \
    --seqs-per-microbatch "${STAGE1A_SEQS_PER_MB}" \
    --grad-accum-steps "${STAGE1A_GRAD_ACCUM}" \
    --lr "${STAGE1B_LR}" \
    --lr-schedule cosine \
    --warmup-frac 0.05 \
    --min-lr-ratio 0.05 \
    --tap-lr-q 5.0e-5 \
    --tap-lr-q-up 1.0e-5 \
    --tap-lr-q-vec 1.0e-4 \
    --tap-lr-gate 5.0e-4 \
    --tap-lr-o-down 1.0e-5 \
    --tap-lr-o-up 1.0e-5 \
    --tap-grad-clip 1.0 \
    --ema-decay "${STAGE1A_EMA_DECAY}" \
    --val-every 100 \
    --val-short-max-len "${STAGE1A_LONG_MIN_LEN}" \
    --val-long-min-len "${STAGE1A_LONG_MIN_LEN}" \
    --val-max-windows "${STAGE1A_VAL_MAX_WINDOWS}" \
    --save-steps 250 \
    --log-steps 20 \
    --seed "$((RUN_SEED + 10))" \
    "${S1B_RESUME_ARGS[@]}" \
    >> "${CURRENT_LOG}" 2>&1

  touch "${STATE_DIR}/phase_05_stage1b_ffn.ok"
fi

S1B_PROBE_CKPT="${S1B_DIR}/best_dual"
if [[ ! -f "${S1B_PROBE_CKPT}/train_state.json" ]]; then
  S1B_PROBE_CKPT="${S1B_DIR}/final"
fi
run_scry_probe "1B_FFN" "stage1" "${S1B_PROBE_CKPT}" "${S1A_WINNER_PL}"

FINAL_SEL_JSON="${RUNS_DIR}/final_stage1_selection.json"
CURRENT_PHASE="phase_05b_rollback_gate"
CURRENT_LOG="${LOGS_DIR}/phase_05b_rollback_gate.log"

if [[ ! -f "${STATE_DIR}/phase_05b_rollback_gate.ok" ]]; then
  write_status "RUNNING" "${CURRENT_PHASE}" "Evaluating HARD rollback gate: 1B-FFN vs 1A winner"
  "${PY}" - "${S1A_SEL_JSON}" "${S1B_DIR}" "${FINAL_SEL_JSON}" "${STAGE1B_SHORT_TOL}" "${STAGE1B_LONG_MIN_GAIN}" "${SCRY_PROBE_DIR}" > "${CURRENT_LOG}" 2>&1 <<'PY'
import json, sys
from pathlib import Path

s1a_path, s1b_dir_s, out_path_s, short_tol_s, long_gain_s, probe_dir_s = sys.argv[1:7]
s1a = json.loads(Path(s1a_path).read_text(encoding="utf-8"))["winner"]
s1b_dir = Path(s1b_dir_s)
probe_dir = Path(probe_dir_s)
short_tol = float(short_tol_s)
long_gain = float(long_gain_s)

def compact_probe(tag: str):
    p = probe_dir / f"{tag}.json"
    if not p.is_file():
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    return {k: d.get(k) for k in ("b1", "b4", "a4_a6", "b_all", "a_all", "overall")}

ckpt_1b = s1b_dir / "best_dual"
if not (ckpt_1b / "train_state.json").is_file():
    ckpt_1b = s1b_dir / "final"
st_1b = json.loads((ckpt_1b / "train_state.json").read_text(encoding="utf-8"))
is_ema_1b = bool(st_1b.get("best_dual_is_ema", False))
vm_1b = (st_1b.get("ema_val_metrics") if is_ema_1b and isinstance(st_1b.get("ema_val_metrics"), dict) else None) or st_1b.get("val_metrics") or {}
if "val_short_al" not in vm_1b:
    mlog = s1b_dir / "train_metrics.jsonl"
    if mlog.is_file():
        for line in mlog.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                if "val_short_al" in rec:
                    vm_1b = rec

s1b_short = float(vm_1b["val_short_al"])
s1b_long = float(vm_1b["val_long_al"])
s1a_short = float(s1a["val_short_al"])
s1a_long = float(s1a["val_long_al"])

gate_short_ok = s1b_short >= (s1a_short - short_tol)
gate_long_ok = s1b_long >= (s1a_long + long_gain)
promote_1b = gate_short_ok and gate_long_ok

if promote_1b:
    selected = {
        "stage": "1B_FFN",
        "arm": "1B_FFN",
        "placement": s1a["placement"],
        "ckpt_dir": str(ckpt_1b),
        "use_ema": is_ema_1b,
        "merge_mode": "full",
        "val_short_al": s1b_short,
        "val_long_al": s1b_long,
        "scry_probe": compact_probe("1B_FFN"),
    }
else:
    selected = {
        "stage": "1A_ROLLBACK",
        "arm": s1a["arm"],
        "placement": s1a["placement"],
        "ckpt_dir": s1a["ckpt_dir"],
        "use_ema": bool(s1a["use_ema"]),
        "merge_mode": "tap_only",
        "val_short_al": s1a_short,
        "val_long_al": s1a_long,
        "scry_probe": s1a.get("scry_probe") or compact_probe(s1a["arm"]),
    }

payload = {
    "stage1a_winner": s1a,
    "stage1b_candidate": {
        "ckpt_dir": str(ckpt_1b),
        "use_ema": is_ema_1b,
        "val_short_al": s1b_short,
        "val_long_al": s1b_long,
        "delta_short_al": s1b_short - s1a_short,
        "delta_long_al": s1b_long - s1a_long,
        "scry_probe": compact_probe("1B_FFN"),
    },
    "gate": {
        "short_tol": short_tol,
        "long_min_gain": long_gain,
        "short_ok": gate_short_ok,
        "long_ok": gate_long_ok,
        "promoted_1b": promote_1b,
        "rolled_back_to_1a": not promote_1b,
    },
    "selected": selected,
}
Path(out_path_s).write_text(json.dumps(payload, indent=2), encoding="utf-8")
print(json.dumps(payload, indent=2))
PY
  touch "${STATE_DIR}/phase_05b_rollback_gate.ok"
fi

SELECTED_STAGE=$("${PY}" -c "import json; print(json.load(open('${FINAL_SEL_JSON}'))['selected']['stage'])")
SELECTED_CKPT=$("${PY}" -c "import json; print(json.load(open('${FINAL_SEL_JSON}'))['selected']['ckpt_dir'])")
SELECTED_PL=$("${PY}" -c "import json; print(json.load(open('${FINAL_SEL_JSON}'))['selected']['placement'])")
SELECTED_MERGE_MODE=$("${PY}" -c "import json; print(json.load(open('${FINAL_SEL_JSON}'))['selected']['merge_mode'])")
SELECTED_USE_EMA=$("${PY}" -c "import json; print('1' if json.load(open('${FINAL_SEL_JSON}'))['selected']['use_ema'] else '0')")
echo "[phase_05b_rollback_gate] SELECTED=${SELECTED_STAGE} mode=${SELECTED_MERGE_MODE} pl=${SELECTED_PL} ema=${SELECTED_USE_EMA} ckpt=${SELECTED_CKPT}"

# ---------------------------------------------------------------------------
# Phase 6: Merge Selected Stage 1 Checkpoint -> runs/v4_mtp_merged/
# ---------------------------------------------------------------------------
CURRENT_PHASE="phase_06_merge"
CURRENT_LOG="${LOGS_DIR}/phase_06_merge.log"

if [[ ! -f "${STATE_DIR}/phase_06_merge.ok" ]]; then
  write_status "RUNNING" "${CURRENT_PHASE}" "Merging ${SELECTED_STAGE} into ${MERGED_DIR} (1x32 MXFP8, head_gate+alpha folded, L36_widen8)"
  MERGE_EXTRA=()
  if [[ "${SELECTED_USE_EMA}" == "1" ]]; then
    MERGE_EXTRA+=(--use-ema)
  fi
  CUDA_VISIBLE_DEVICES="" "${PY}" "${SCRIPT_DIR}/merge_stage1_mtp.py" \
    --base-model-dir "${MODEL_DIR}" \
    --base-mtp-merged "${BASE_MTP_MERGED}" \
    --stage1-dir "${SELECTED_CKPT}" \
    --output-dir "${MERGED_DIR}" \
    --merge-mode "${SELECTED_MERGE_MODE}" \
    --scale-granularity 1x32 \
    --output-dtype fp8 \
    --heads-dtype bf16 \
    --tap-placement "${SELECTED_PL}" \
    --global-kv-index-policy L36_widen8 \
    --block-len "${MERGE_BLOCK_LEN}" \
    "${MERGE_EXTRA[@]}" \
    > "${CURRENT_LOG}" 2>&1
  touch "${STATE_DIR}/phase_06_merge.ok"
fi
echo "[phase_06_merge] DONE -> ${MERGED_DIR}/mtp_merged.safetensors"

# ---------------------------------------------------------------------------
# Phase 7: LiteTree Recording (1,024 prompts, B=16, TP=8, L36_widen8) & Training
# ---------------------------------------------------------------------------
CURRENT_PHASE="phase_07a_litetree_record"
CURRENT_LOG="${LOGS_DIR}/phase_07a_litetree_record.log"

if [[ ! -f "${STATE_DIR}/phase_07a_litetree_record.ok" ]]; then
  write_status "RUNNING" "${CURRENT_PHASE}" "Recording LiteTree steps (${LITETREE_NUM_PROMPTS} prompts, B=${LITETREE_RECORD_BATCH_SIZE}, TP=${LITETREE_TP}, L36_widen8)"
  "${TORCHRUN[@]}" --standalone --nproc_per_node="${LITETREE_TP}" \
    "${SCRIPT_DIR}/train_litetree_hybrid.py" \
    --mode record \
    --drafter-kind stage1_dspark \
    --tp-size "${LITETREE_TP}" \
    --model-dir "${MODEL_DIR}" \
    --mtp-merged "${MERGED_DIR}" \
    --corpus-path "${TRAIN_JSONL}" \
    --output-dir "${LT_STEPS_DIR}" \
    --max-prompts "${LITETREE_NUM_PROMPTS}" \
    --max-new-tokens "${LITETREE_MAX_NEW}" \
    --max-seq-len "${MAX_ONLINE_SEQ_LEN}" \
    --block-len "${MERGE_BLOCK_LEN}" \
    --no-carry \
    --n-nodes "${LITETREE_N_NODES}" \
    --record-batch-size "${LITETREE_RECORD_BATCH_SIZE}" \
    --parent-mix-k "${LITETREE_PARENT_MIX_K}" \
    --temperature "${EVAL_TEMPERATURE}" \
    --global-kv-index-policy L36_widen8 \
    --tap-placement "${SELECTED_PL}" \
    --resume-record \
    --seed "${RUN_SEED}" \
    > "${CURRENT_LOG}" 2>&1
  touch "${STATE_DIR}/phase_07a_litetree_record.ok"
fi
echo "[phase_07a_litetree_record] DONE -> ${LT_STEPS_DIR}"

CURRENT_PHASE="phase_07b_litetree_train"
CURRENT_LOG="${LOGS_DIR}/phase_07b_litetree_train.log"

if [[ ! -f "${STATE_DIR}/phase_07b_litetree_train.ok" ]]; then
  write_status "RUNNING" "${CURRENT_PHASE}" "Training LiteTree v4 on recorded steps -> ${MERGED_DIR}/litetree"
  CUDA_VISIBLE_DEVICES=0 "${PY}" "${SCRIPT_DIR}/train_litetree_hybrid.py" \
    --mode train \
    --data "${LT_STEPS_DIR}" \
    --output-dir "${MERGED_DIR}" \
    --n-nodes "${LITETREE_N_NODES}" \
    --epochs "${LITETREE_EPOCHS}" \
    --patience "${LITETREE_PATIENCE}" \
    --lr "${LITETREE_LR}" \
    --lr-wide "${LITETREE_LR_WIDE}" \
    --weight-decay "${LITETREE_WD}" \
    --hidden-dropout "${LITETREE_HIDDEN_DROPOUT}" \
    --warmup-steps "${LITETREE_WARMUP_STEPS}" \
    --ema-decay "${LITETREE_EMA_DECAY}" \
    --fuse-dspark-markov \
    --markov-init-safetensors "${MERGED_DIR}/mtp_merged.safetensors" \
    --seed "${RUN_SEED}" \
    --device cuda:0 \
    > "${CURRENT_LOG}" 2>&1
  touch "${STATE_DIR}/phase_07b_litetree_train.ok"
fi
echo "[phase_07b_litetree_train] DONE -> ${V4_LITETREE_DIR}"

# ---------------------------------------------------------------------------
# Phase 8: Dual Online T=1.0 Eval (eval_60 + eval_long_copy_16: v4 vs v4_no_tap vs v3.1)
# ---------------------------------------------------------------------------
run_eval_job() {
  local tag="$1"
  local prompts_jsonl="$2"
  local mtp_path="$3"
  local lt_dir="$4"
  local max_seq="$5"
  local idx_policy="$6"
  local skip_tap="$7"
  local out_json="${EVAL_DIR}/${tag}.json"
  local stamp="${STATE_DIR}/phase_08_${tag}.ok"

  CURRENT_PHASE="phase_08_${tag}"
  CURRENT_LOG="${LOGS_DIR}/phase_08_${tag}.log"

  if [[ -f "${stamp}" ]]; then
    echo "[${CURRENT_PHASE}] Already complete -> ${out_json}"
    return 0
  fi

  write_status "RUNNING" "${CURRENT_PHASE}" "Online T=${EVAL_TEMPERATURE} eval ${tag}"
  local extra_args=()
  if [[ -n "${lt_dir}" && -d "${lt_dir}" ]]; then
    extra_args+=(--litetree-dir "${lt_dir}")
  fi
  if [[ "${skip_tap}" == "1" ]]; then
    extra_args+=(--skip-global-kv-tap)
  fi

  "${TORCHRUN[@]}" --standalone --nproc_per_node="${EVAL_TP}" \
    "${SCRIPT_DIR}/eval_localspark_al.py" \
    --mode stage1_localspark \
    --tp-size "${EVAL_TP}" \
    --model-dir "${MODEL_DIR}" \
    --mtp-merged "${mtp_path}" \
    --prompts "${prompts_jsonl}" \
    --output-json "${out_json}" \
    --max-seq-len "${max_seq}" \
    --max-new-tokens "${EVAL_MAX_NEW}" \
    --temperature "${EVAL_TEMPERATURE}" \
    --block-len "${MERGE_BLOCK_LEN}" \
    --no-carry \
    --global-kv-index-policy "${idx_policy}" \
    --seed "${EVAL_SEED}" \
    "${extra_args[@]}" \
    > "${CURRENT_LOG}" 2>&1

  touch "${stamp}"
  echo "[${CURRENT_PHASE}] DONE -> ${out_json}"
}

V31_LT_RESOLVED=""
if [[ -d "${V31_LITETREE_DIR}" ]]; then
  V31_LT_RESOLVED="${V31_LITETREE_DIR}"
fi

# eval_60 short/medium suite
run_eval_job "eval60_v4"        "${EVAL_60_PATH}"      "${MERGED_DIR}"      "${V4_LITETREE_DIR}" 8192                 "L36_widen8" 0
run_eval_job "eval60_v4_no_tap" "${EVAL_60_PATH}"      "${MERGED_DIR}"      "${V4_LITETREE_DIR}" 8192                 "L36_widen8" 1
run_eval_job "eval60_v31"       "${EVAL_60_PATH}"      "${BASE_MTP_MERGED}" "${V31_LT_RESOLVED}" 8192                 "L36_step0"  0

# eval_long_copy_16 held-out long-copy suite
run_eval_job "long16_v4"        "${EVAL_LONG16_JSONL}" "${MERGED_DIR}"      "${V4_LITETREE_DIR}" "${MAX_ONLINE_SEQ_LEN}" "L36_widen8" 0
run_eval_job "long16_v4_no_tap" "${EVAL_LONG16_JSONL}" "${MERGED_DIR}"      "${V4_LITETREE_DIR}" "${MAX_ONLINE_SEQ_LEN}" "L36_widen8" 1
run_eval_job "long16_v31"       "${EVAL_LONG16_JSONL}" "${BASE_MTP_MERGED}" "${V31_LT_RESOLVED}" "${MAX_ONLINE_SEQ_LEN}" "L36_step0"  0

# ---------------------------------------------------------------------------
# Emit Consolidated PHASE_SUMMARY.json & Mark Complete (Node Kept Alive, GPUs Clean)
# ---------------------------------------------------------------------------
CURRENT_PHASE="phase_09_summary"
CURRENT_LOG="${LOGS_DIR}/phase_09_summary.log"

"${PY}" - "${WORK_DIR}" > "${CURRENT_LOG}" 2>&1 <<'PY'
import json, sys, time
from pathlib import Path

work_dir = Path(sys.argv[1])
def load_opt(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None

def extract_eval_tau(rep):
    if not isinstance(rep, dict):
        return None
    out = {}
    for k, v in (rep.get("variants") or {}).items():
        if isinstance(v, dict):
            val = v.get("pooled_tau", v.get("tau"))
            if val is not None:
                out[k] = round(float(val), 4)
    return out

def compact_probe(rep):
    if not isinstance(rep, dict):
        return None
    return {k: rep.get(k) for k in ("placement", "index_policy", "b1", "b4", "a4_a6", "b_all", "a_all", "overall")}

eval_dir = work_dir / "runs" / "eval_v4"
probe_dir = work_dir / "runs" / "scry_probe"
summary = {
    "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "work_dir": str(work_dir),
    "corpus_manifest": load_opt(work_dir / "corpus_v4" / "corpus_manifest.json"),
    "stage0_summary": load_opt(work_dir / "stage0_init" / "stage0_summary.json"),
    "stage1a_selection": load_opt(work_dir / "runs" / "stage1a_selection.json"),
    "final_stage1_selection": load_opt(work_dir / "runs" / "final_stage1_selection.json"),
    "scry_probe": {
        tag: compact_probe(load_opt(probe_dir / f"{tag}.json"))
        for tag in ("v31_notap", "1A_P2_C1", "1A_P2_C2", "1A_P1_C1", "1A_P1_C2", "1B_FFN")
    },
    "merge_manifest": load_opt(work_dir / "runs" / "v4_mtp_merged" / "merge_manifest.json"),
    "online_eval_tau": {
        name: extract_eval_tau(load_opt(eval_dir / f"{name}.json"))
        for name in ("eval60_v4", "eval60_v4_no_tap", "eval60_v31", "long16_v4", "long16_v4_no_tap", "long16_v31")
    },
}
out_p = work_dir / "PHASE_SUMMARY.json"
out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary["online_eval_tau"], indent=2))
PY

touch "${STATE_DIR}/LOCALSPARK_V4_DONE"
write_status "COMPLETED" "done" "All 8 LocalSpark v4 phases complete; GPUs idle and node alive."
echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] === LOCALSPARK V4 PIPELINE COMPLETED CLEANLY ==="
