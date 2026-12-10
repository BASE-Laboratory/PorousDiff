#!/bin/bash
#SBATCH --job-name=carbon-cond-96
#SBATCH --account=brics.u6uc
#SBATCH --partition=workq
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --signal=B:USR1@600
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

EXPERIMENT="${EXPERIMENT:-carbon_conditional_96_v2}"
VERSION="${VERSION:-carbon_calibrated_v1}"
MAX_TRAIN_STEPS="${MAX_TRAIN_STEPS:-15000}"
EPOCHS="${EPOCHS:-1000}"
STATES_STR="${STATES:-Op008mVV=0.008 Op018mVV=0.018 Op033mVV=0.033}"
read -r -a STATES_ARR <<< "$STATES_STR"

EXTRA_ARGS=()
if [ -n "${EXTRA_TRAIN_ARGS:-}" ]; then
    read -r -a EXTRA_ARGS <<< "$EXTRA_TRAIN_ARGS"
fi

RESUME_ARGS=()
if [ -f "${POROUSDIFF_ROOT}/checkpoints/${EXPERIMENT}/latest.pth" ]; then
    echo "Existing checkpoint detected; resuming step-exact state automatically."
    RESUME_ARGS+=(--resume)
fi

echo "Started: $(date -u)"
echo "Job ID: ${SLURM_JOB_ID:-local}"
echo "Node: $(hostname)"
echo "Experiment: ${EXPERIMENT} (max_train_steps=${MAX_TRAIN_STEPS})"
echo "Training states: ${STATES_ARR[*]}"
nvidia-smi

exec python -u scripts/training/train_carbon_conditional_96.py \
    --experiment "$EXPERIMENT" \
    --version "$VERSION" \
    --states "${STATES_ARR[@]}" \
    --patch-size "${PATCH_SIZE:-96}" \
    --channels "${CHANNELS:-32,64,128}" \
    --schedule "${SCHEDULE:-zero_snr_scaled_linear}" \
    --prediction-type "${PREDICTION_TYPE:-v_prediction}" \
    --conditioning-mode "${CONDITIONING_MODE:-multiscale_fourier}" \
    --fourier-max-period "${FOURIER_MAX_PERIOD:-1.5}" \
    --max-train-steps "$MAX_TRAIN_STEPS" \
    --lr-schedule "${LR_SCHEDULE:-cosine}" \
    --warmup-steps "${WARMUP_STEPS:-500}" \
    --sample-val-every-steps "${SAMPLE_VAL_EVERY_STEPS:-2500}" \
    --epochs "$EPOCHS" \
    --batch-size "${BATCH_SIZE:-4}" \
    --grad-accum "${GRAD_ACCUM:-2}" \
    --lr "${LR:-2e-4}" \
    --amp bf16 \
    --num-workers 4 \
    --save-every 10 \
    --seed "${SEED:-42}" \
    "${EXTRA_ARGS[@]}" \
    "${RESUME_ARGS[@]}"
