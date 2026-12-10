#!/bin/bash
#SBATCH --job-name=carbon-sample-96
#SBATCH --account=brics.u6uc
#SBATCH --partition=workq
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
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
EVAL_STATES_STR="${EVAL_STATES:-Op008mVV=0.008 Op018mVV=0.018 Op033mVV=0.033}"
read -r -a EVAL_STATES_ARR <<< "$EVAL_STATES_STR"
HELDOUT_STR="${HELDOUT_STATES:-}"
read -r -a HELDOUT_ARR <<< "$HELDOUT_STR"
SWEEP_LOADS="${SWEEP_LOADS:-0.008,0.013,0.018,0.023,0.028,0.033,0.038,0.043,0.048,0.053}"

echo "Started: $(date -u)"
echo "Job ID: ${SLURM_JOB_ID:-local}"
nvidia-smi

REV_ARGS=()
if [ "${RUN_REV_STUDY:-0}" = "1" ]; then
    REV_ARGS+=(--tiled-shape "${TILED_SHAPE:-96,192,192}")
    if python -c "import openimpala" >/dev/null 2>&1; then
        REV_ARGS+=(--run-rev-study)
    else
        echo "Warning: openimpala not installed in $VENV_DIR; generating tiled slab without --run-rev-study."
    fi
fi

STATE_SOURCE_SAMPLE_ARGS=()
STATE_SOURCE_EVAL_ARGS=()
if [ -n "${MANIFEST_JSON:-}" ]; then
    STATE_SOURCE_SAMPLE_ARGS+=(--manifest-json "$MANIFEST_JSON")
    STATE_SOURCE_EVAL_ARGS+=(--manifest-json "$MANIFEST_JSON")
else
    STATE_SOURCE_SAMPLE_ARGS+=(--eval-states "${EVAL_STATES_ARR[@]}")
    STATE_SOURCE_EVAL_ARGS+=(--states "${EVAL_STATES_ARR[@]}")
fi

python -u scripts/evaluation/sample_carbon_conditional_96.py \
    --experiment "$EXPERIMENT" \
    --sampler "${SAMPLER:-ddim}" \
    --steps "${STEPS:-100}" \
    --guidance-scale "${GUIDANCE_SCALE:-1.5}" \
    --num-samples "${NUM_SAMPLES:-20}" \
    --batch-size "${BATCH_SIZE:-4}" \
    "${STATE_SOURCE_SAMPLE_ARGS[@]}" \
    --sweep-loads "$SWEEP_LOADS" \
    --export-openimpala \
    "${REV_ARGS[@]}"

HELDOUT_ARGS=()
if [ "${#HELDOUT_ARR[@]}" -gt 0 ]; then
    HELDOUT_ARGS+=(--heldout-states "${HELDOUT_ARR[@]}")
fi

python -u scripts/evaluation/evaluate_beamtime_multiplier.py \
    --experiments "$EXPERIMENT" \
    --version "$VERSION" \
    --patch-size "${PATCH_SIZE:-96}" \
    --export-real-openimpala \
    "${STATE_SOURCE_EVAL_ARGS[@]}" \
    "${HELDOUT_ARGS[@]}"

echo "Finished: $(date -u)"
