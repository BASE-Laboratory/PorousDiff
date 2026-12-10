#!/bin/bash
#SBATCH --job-name=carbon-segment
#SBATCH --account=brics.u6uc
#SBATCH --partition=workq
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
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

DATASETS_STR="${DATASETS:-Op008mVV Op018mVV Op033mVV}"
read -r -a DATASET_ARR <<< "$DATASETS_STR"
VERSION="${VERSION:-carbon_calibrated_v1}"
DELTA_THRESHOLD="${DELTA_THRESHOLD:-5500}"

COAT_ARGS=()
if [ -n "${COATING_THRESHOLD:-}" ]; then
    COAT_ARGS+=(--coating-threshold "$COATING_THRESHOLD" --strip-halo-px "${STRIP_HALO_PX:-1}")
fi

echo "Job ID: ${SLURM_JOB_ID:-local}"
echo "Started: $(date -u)"
echo "Datasets: ${DATASET_ARR[*]}"
echo "Version: ${VERSION} (delta_threshold=${DELTA_THRESHOLD}, circular ROI + Z-artifact gating)"

python -u scripts/preprocessing/segment_carbon_xct.py \
    --datasets "${DATASET_ARR[@]}" \
    --version "$VERSION" \
    --delta-threshold "$DELTA_THRESHOLD" \
    --sigma 32 \
    --roi-radius-fraction 0.70 \
    --expected-slices "${EXPECTED_SLICES:-0}" \
    "${COAT_ARGS[@]}" \
    --overwrite

echo "All carbon datasets segmented successfully."
echo "Finished: $(date -u)"
