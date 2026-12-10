#!/bin/bash
#SBATCH --job-name=carbon-cond-bench
#SBATCH --account=brics.u6uc
#SBATCH --partition=workq
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

if [ -n "${POROUSDIFF_ROOT:-}" ]; then
    CODE_DIR="${CODE_DIR:-${POROUSDIFF_ROOT}/code/PorousDiff}"
    if [ ! -d "$CODE_DIR" ]; then
        CODE_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
    fi
else
    CODE_DIR="${CODE_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
    export POROUSDIFF_ROOT="$CODE_DIR"
fi
VENV_DIR="${VENV_DIR:-${POROUSDIFF_ROOT}/.venv}"
if [ ! -d "$VENV_DIR" ] && [ -d "${CODE_DIR}/.venv" ]; then
    VENV_DIR="${CODE_DIR}/.venv"
fi

mkdir -p logs "${CODE_DIR}/logs"
cd "$CODE_DIR"
source "$VENV_DIR/bin/activate"
export PYTHONPATH="${CODE_DIR}:${PYTHONPATH:-}"

EXPERIMENT="${EXPERIMENT:-carbon_conditional_96_benchmark}"
VERSION="${VERSION:-carbon_calibrated_v1}"
BENCH_STEPS="${BENCH_STEPS:-200}"
LOG_EVERY="${LOG_EVERY:-20}"

DATA_ARGS=()
if [ -n "${MANIFEST:-}" ] && [ -f "$MANIFEST" ]; then
    DATA_ARGS+=(--manifest-json "$MANIFEST" --data-root "${DATA_ROOT:-$(dirname "$MANIFEST")}")
else
    STATES_STR="${STATES:-Op008mVV=0.008 Op018mVV=0.018 Op033mVV=0.033}"
    read -r -a STATES_ARR <<< "$STATES_STR"
    DATA_ARGS+=(--states "${STATES_ARR[@]}")
fi

echo "Started 20-minute GH200 Throughput & Memory Probe: $(date -u)"
nvidia-smi

python -u scripts/training/train_carbon_conditional_96.py \
    --experiment "$EXPERIMENT" \
    --version "$VERSION" \
    "${DATA_ARGS[@]}" \
    --max-train-steps "$BENCH_STEPS" \
    --lr-schedule cosine \
    --warmup-steps 20 \
    --fourier-max-period "${FOURIER_MAX_PERIOD:-1.5}" \
    --batch-size "${BATCH_SIZE:-4}" \
    --grad-accum "${GRAD_ACCUM:-2}" \
    --amp bf16 \
    --num-workers 4 \
    --log-every "$LOG_EVERY" \
    --max-val-steps 10

SUMMARY_JSON="${POROUSDIFF_ROOT}/checkpoints/${EXPERIMENT}/throughput_summary.json"
if [ -f "$SUMMARY_JSON" ]; then
    echo "=== GH200 Throughput & Peak Memory Summary ==="
    cat "$SUMMARY_JSON"
fi

echo "Finished: $(date -u)"
