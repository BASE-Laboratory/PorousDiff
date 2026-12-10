#!/bin/bash
#SBATCH --job-name=porousdiff-campaign
#SBATCH --account=brics.u6uc
#SBATCH --partition=workq
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=18:00:00
#SBATCH --signal=B:USR1@600
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# Staged Slurm campaign runner (STAGE = check | gate1 | loo | arms | transport | all)
#   check:     CPU dataset check (units, patch shapes, split isolation, XY isotropy, MC vs CC SSA)
#   gate1:     1-seed Virgin Carbon Felt held-out load check + guidance sweep + orthoslices
#   loo:       Leave-one-out across every interior Virgin Carbon Felt load
#   arms:      3-arm coated-electrode comparison at a fixed training step budget:
#                Arm A (coated_endpoints):       K=2 endpoint coated scans only
#                Arm B (coated_plus_virgin):     Virgin Carbon Felt + same K=2 endpoint coated scans
#                Arm C (all_coated_plus_virgin): All non-heldout coated + Virgin scans
#   transport: Held-out evaluation, Lagrangian slab compression, OpenImpala v5.2 PDE, and Newman ASR sweep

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
DATA_ROOT="${DATA_ROOT:-${POROUSDIFF_ROOT}/data/multi_electrode}"
MANIFEST="${MANIFEST:-${DATA_ROOT}/bundle_manifest.json}"

mkdir -p logs "${CODE_DIR}/logs"
cd "$CODE_DIR"
source "$VENV_DIR/bin/activate"
export PYTHONPATH="${CODE_DIR}:${PYTHONPATH:-}"

ACTIVE_PID=""
PREEMPTED=0
_forward_preempt_signal() {
    local sig="$1"
    PREEMPTED=1
    echo "[Slurm signal ${sig}] Forwarding to child PID=${ACTIVE_PID:-none} for mid-epoch checkpoint..." >&2
    if [ -n "$ACTIVE_PID" ] && kill -0 "$ACTIVE_PID" 2>/dev/null; then
        kill -s "$sig" "$ACTIVE_PID" 2>/dev/null || true
        wait "$ACTIVE_PID" || true
    fi
    exit 0
}
trap '_forward_preempt_signal USR1' USR1
trap '_forward_preempt_signal TERM' TERM

run_preemptible() {
    "$@" &
    ACTIVE_PID=$!
    set +e
    wait "$ACTIVE_PID"
    local rc=$?
    set -e
    ACTIVE_PID=""
    if [ "$PREEMPTED" -eq 1 ]; then
        exit 0
    fi
    return "$rc"
}

STAGE="${STAGE:-all}"
CAMPAIGN="${CAMPAIGN:-v06_paper}"
VERSION="${VERSION:-carbon_calibrated_v1}"
PATCH_SIZE="${PATCH_SIZE:-96}"
MAX_TRAIN_STEPS="${MAX_TRAIN_STEPS:-15000}"
WARMUP_STEPS="${WARMUP_STEPS:-500}"
SAMPLE_VAL_EVERY_STEPS="${SAMPLE_VAL_EVERY_STEPS:-2500}"
FOURIER_MAX_PERIOD="${FOURIER_MAX_PERIOD:-1.5}"
CONDITIONING_MODE="${CONDITIONING_MODE:-multiscale_fourier}"
EPOCHS="${EPOCHS:-1000}"
BATCH_SIZE="${BATCH_SIZE:-4}"
GRAD_ACCUM="${GRAD_ACCUM:-2}"
LR="${LR:-2e-4}"
STEPS="${STEPS:-100}"
NUM_SAMPLES="${NUM_SAMPLES:-20}"
GUIDANCE_SCALE="${GUIDANCE_SCALE:-1.5}"
SEEDS="${SEEDS:-42 43 44}"
read -r -a SEED_ARR <<< "$SEEDS"

EXTRA_TRAIN=()
if [ -n "${EXTRA_TRAIN_ARGS:-}" ]; then
    read -r -a EXTRA_TRAIN <<< "$EXTRA_TRAIN_ARGS"
fi

HAS_OPENIMPALA=0
if python -u scripts/evaluate.py --check-openimpala >/dev/null 2>&1; then
    HAS_OPENIMPALA=1
fi

STRESS_ARGS=()
if [ "${USE_STRESS_KPA:-auto}" = "1" ]; then
    STRESS_ARGS+=(--use-stress-kpa)
elif [ "${USE_STRESS_KPA:-auto}" = "auto" ] && [ -f "$MANIFEST" ]; then
    ENV_INFO=$(python -u scripts/evaluate.py --manifest-json "$MANIFEST" --print-campaign-arms env)
    AUTO_KPA=$(echo "$ENV_INFO" | awk -F= '/^USE_STRESS_KPA=/{print $2}')
    if [ "$AUTO_KPA" = "1" ]; then
        STRESS_ARGS+=(--use-stress-kpa)
    fi
fi

PHYSICS_ARGS=()
if [ "${PHYSICS_LOSS:-1}" = "1" ]; then
    PHYSICS_ARGS+=(--physics-loss)
fi

run_check() {
    echo "=== [Stage: check] Dataset & Patch Bundle Check ==="
    AUDIT_JSON="${POROUSDIFF_ROOT}/results/${CAMPAIGN}/dataset_check.json"
    python -u scripts/check_dataset.py \
        --manifest-json "$MANIFEST" \
        --data-root "$DATA_ROOT" \
        --version "$VERSION" \
        --patch-size "$PATCH_SIZE" \
        --monotonic-slack "${MONOTONIC_SLACK:-0.015}" \
        --out-json "$AUDIT_JSON"
}

run_gate1() {
    echo "=== [Stage: gate1] 1-Seed Virgin Carbon Felt Held-Out Load Check ==="
    VIRGIN_CFG=$(python -u scripts/evaluate.py --manifest-json "$MANIFEST" --print-campaign-arms virgin)
    AUTO_MID=$(echo "$VIRGIN_CFG" | awk -F= '/^VIRGIN_MID=/{print $2}')
    VIRGIN_ALL=$(echo "$VIRGIN_CFG" | awk -F= '/^VIRGIN_ALL=/{print $2}')
    G1_HELDOUT="${GATE1_HELDOUT:-$AUTO_MID}"
    read -r -a VIRGIN_ALL_ARR <<< "$VIRGIN_ALL"
    G1_TRAIN_ARR=()
    for st in "${VIRGIN_ALL_ARR[@]}"; do
        if [ "$st" != "$G1_HELDOUT" ]; then
            G1_TRAIN_ARR+=("$st")
        fi
    done

    G1_EXP="${CAMPAIGN}_gate1_virgin"
    G1_SEED="${SEED_ARR[0]}"
    G1_RESUME=()
    if [ -f "${POROUSDIFF_ROOT}/checkpoints/${G1_EXP}/latest.pth" ]; then
        G1_RESUME+=(--resume)
    fi

    run_preemptible python -u scripts/train.py \
        --experiment "$G1_EXP" \
        --seed "$G1_SEED" \
        --data-root "$DATA_ROOT" \
        --manifest-json "$MANIFEST" \
        --version "$VERSION" \
        --patch-size "$PATCH_SIZE" \
        --include-states "${G1_TRAIN_ARR[@]}" \
        --conditioning-mode "$CONDITIONING_MODE" \
        --fourier-max-period "$FOURIER_MAX_PERIOD" \
        --max-train-steps "$MAX_TRAIN_STEPS" \
        --lr-schedule cosine \
        --warmup-steps "$WARMUP_STEPS" \
        --sample-val-every-steps "$SAMPLE_VAL_EVERY_STEPS" \
        --epochs "$EPOCHS" \
        --batch-size "$BATCH_SIZE" \
        --grad-accum "$GRAD_ACCUM" \
        --lr "$LR" \
        --amp bf16 \
        --num-workers 4 \
        "${STRESS_ARGS[@]}" \
        "${PHYSICS_ARGS[@]}" \
        "${EXTRA_TRAIN[@]}" \
        "${G1_RESUME[@]}"

    G1_EVAL="${POROUSDIFF_ROOT}/results/${G1_EXP}/evaluation"
    OI_FLAG=()
    if [ "$HAS_OPENIMPALA" = "1" ] && [ "${RUN_OPENIMPALA:-1}" = "1" ]; then
        OI_FLAG+=(--run-openimpala --max-openimpala-per-method "${MAX_OPENIMPALA_PER_METHOD:-5}")
    fi

    if [ "${RUN_CFG_SWEEP:-1}" = "1" ]; then
        GUIDANCE_SWEEP="${GUIDANCE_SWEEP:-1.0 1.25 1.5 2.0}"
        read -r -a CFG_ARR <<< "$GUIDANCE_SWEEP"
        echo "=== [Gate 1 Guidance Sweep: ${CFG_ARR[*]}] ==="
        for W_VAL in "${CFG_ARR[@]}"; do
            W_TAG="${W_VAL//./p}"
            SUBDIR="samples_cfg${W_TAG}"
            run_preemptible python -u scripts/sample.py \
                --experiment "$G1_EXP" \
                --seed "$G1_SEED" \
                --manifest-json "$MANIFEST" \
                --eval-states "$G1_HELDOUT" \
                --sampler ddim \
                --steps "$STEPS" \
                --guidance-scale "$W_VAL" \
                --num-samples "$NUM_SAMPLES" \
                --batch-size "$BATCH_SIZE" \
                --samples-subdir "$SUBDIR" \
                --sweep-loads ""

            run_preemptible python -u scripts/evaluate.py \
                --experiments "porousdiff=${G1_EXP}" \
                --samples-subdir "$SUBDIR" \
                --data-root "$DATA_ROOT" \
                --out-dir "${G1_EVAL}_cfg${W_TAG}" \
                --manifest-json "$MANIFEST" \
                --version "$VERSION" \
                --patch-size "$PATCH_SIZE" \
                --heldout-states "$G1_HELDOUT"
        done

        BEST_W=$(python -u scripts/evaluate.py --select-best-guidance "$G1_EVAL" "$G1_HELDOUT" "${CFG_ARR[@]}")
        echo "Selected Gate 1 guidance_scale=${BEST_W} (saved to ${G1_EVAL}/guidance_sweep_summary.json)"
        GUIDANCE_SCALE="$BEST_W"
    fi

    run_preemptible python -u scripts/sample.py \
        --experiment "$G1_EXP" \
        --seed "$G1_SEED" \
        --manifest-json "$MANIFEST" \
        --eval-states "${VIRGIN_ALL_ARR[@]}" \
        --sampler ddim \
        --steps "$STEPS" \
        --guidance-scale "$GUIDANCE_SCALE" \
        --num-samples "$NUM_SAMPLES" \
        --batch-size "$BATCH_SIZE" \
        --sweep-loads "" \
        --export-openimpala

    run_preemptible python -u scripts/evaluate.py \
        --experiments "porousdiff=${G1_EXP}" \
        --data-root "$DATA_ROOT" \
        --out-dir "$G1_EVAL" \
        --manifest-json "$MANIFEST" \
        --version "$VERSION" \
        --patch-size "$PATCH_SIZE" \
        --heldout-states "$G1_HELDOUT" \
        --assert-gate1 \
        --gate1-max-rel-sf-err "${GATE1_MAX_REL_SF_ERR:-0.20}" \
        --gate1-max-rel-aniso-err "${GATE1_MAX_REL_ANISO_ERR:-0.35}" \
        --gate1-max-rel-tau-err "${GATE1_MAX_REL_TAU_ERR:-0.35}" \
        "${OI_FLAG[@]}"
}

run_loo() {
    echo "=== [Stage: loo] Virgin Carbon Felt Leave-One-Out Across Interior Loads ==="
    VIRGIN_CFG=$(python -u scripts/evaluate.py --manifest-json "$MANIFEST" --print-campaign-arms virgin)
    V_ALL_STR=$(echo "$VIRGIN_CFG" | awk -F= '/^VIRGIN_ALL=/{print $2}')
    V_INT_STR=$(echo "$VIRGIN_CFG" | awk -F= '/^VIRGIN_INTERIOR=/{print $2}')
    read -r -a V_ALL_ARR <<< "$V_ALL_STR"
    read -r -a V_INT_ARR <<< "$V_INT_STR"

    LOO_SEED="${SEED_ARR[0]}"
    LOO_ROOT="${POROUSDIFF_ROOT}/results/${CAMPAIGN}/virgin_loo"
    mkdir -p "$LOO_ROOT"

    for H_ST in "${V_INT_ARR[@]}"; do
        echo "--- [Virgin LOO] Holding out interior state: ${H_ST} ---"
        TRAIN_ARR=()
        for st in "${V_ALL_ARR[@]}"; do
            if [ "$st" != "$H_ST" ]; then
                TRAIN_ARR+=("$st")
            fi
        done

        LOO_EXP="${CAMPAIGN}_loo_${H_ST}"
        LOO_RES=()
        if [ -f "${POROUSDIFF_ROOT}/checkpoints/${LOO_EXP}/latest.pth" ]; then
            LOO_RES+=(--resume)
        fi

        run_preemptible python -u scripts/train.py \
            --experiment "$LOO_EXP" \
            --seed "$LOO_SEED" \
            --data-root "$DATA_ROOT" \
            --manifest-json "$MANIFEST" \
            --version "$VERSION" \
            --patch-size "$PATCH_SIZE" \
            --include-states "${TRAIN_ARR[@]}" \
            --conditioning-mode "$CONDITIONING_MODE" \
            --fourier-max-period "$FOURIER_MAX_PERIOD" \
            --max-train-steps "$MAX_TRAIN_STEPS" \
            --lr-schedule cosine \
            --warmup-steps "$WARMUP_STEPS" \
            --sample-val-every-steps "$SAMPLE_VAL_EVERY_STEPS" \
            --epochs "$EPOCHS" \
            --batch-size "$BATCH_SIZE" \
            --grad-accum "$GRAD_ACCUM" \
            --lr "$LR" \
            --amp bf16 \
            --num-workers 4 \
            "${STRESS_ARGS[@]}" \
            "${PHYSICS_ARGS[@]}" \
            "${EXTRA_TRAIN[@]}" \
            "${LOO_RES[@]}"

        run_preemptible python -u scripts/sample.py \
            --experiment "$LOO_EXP" \
            --seed "$LOO_SEED" \
            --manifest-json "$MANIFEST" \
            --eval-states "$H_ST" \
            --sampler ddim \
            --steps "$STEPS" \
            --guidance-scale "$GUIDANCE_SCALE" \
            --num-samples "$NUM_SAMPLES" \
            --batch-size "$BATCH_SIZE" \
            --sweep-loads ""

        run_preemptible python -u scripts/evaluate.py \
            --experiments "porousdiff=${LOO_EXP}" \
            --data-root "$DATA_ROOT" \
            --out-dir "${LOO_ROOT}/${H_ST}" \
            --manifest-json "$MANIFEST" \
            --version "$VERSION" \
            --patch-size "$PATCH_SIZE" \
            --heldout-states "$H_ST"
    done

    python -u scripts/evaluate.py --summarize-loo "$LOO_ROOT" "${V_INT_ARR[@]}"
}

train_and_sample_arm() {
    local arm_base="$1"
    shift
    local include_states=("$@")

    for SEED_VAL in "${SEED_ARR[@]}"; do
        if [ "${#SEED_ARR[@]}" -gt 1 ]; then
            CUR_EXP="${arm_base}_s${SEED_VAL}"
        else
            CUR_EXP="$arm_base"
        fi
        RESUME_ARGS=()
        if [ -f "${POROUSDIFF_ROOT}/checkpoints/${CUR_EXP}/latest.pth" ]; then
            RESUME_ARGS+=(--resume)
        fi

        run_preemptible python -u scripts/train.py \
            --experiment "$CUR_EXP" \
            --seed "$SEED_VAL" \
            --data-root "$DATA_ROOT" \
            --manifest-json "$MANIFEST" \
            --version "$VERSION" \
            --patch-size "$PATCH_SIZE" \
            --include-states "${include_states[@]}" \
            --balanced-sampling \
            --conditioning-mode "$CONDITIONING_MODE" \
            --fourier-max-period "$FOURIER_MAX_PERIOD" \
            --max-train-steps "$MAX_TRAIN_STEPS" \
            --lr-schedule cosine \
            --warmup-steps "$WARMUP_STEPS" \
            --sample-val-every-steps "$SAMPLE_VAL_EVERY_STEPS" \
            --epochs "$EPOCHS" \
            --batch-size "$BATCH_SIZE" \
            --grad-accum "$GRAD_ACCUM" \
            --lr "$LR" \
            --amp bf16 \
            --num-workers 4 \
            "${STRESS_ARGS[@]}" \
            "${PHYSICS_ARGS[@]}" \
            "${EXTRA_TRAIN[@]}" \
            "${RESUME_ARGS[@]}"

        REV_ARGS=()
        if [ "${RUN_REV_STUDY:-1}" = "1" ] && [ "$SEED_VAL" = "${SEED_ARR[0]}" ] && [[ "$arm_base" == *"fewshot"* ]]; then
            REV_ARGS+=(--tiled-shape "${TILED_SHAPE:-96,192,192}")
            if [ "$HAS_OPENIMPALA" = "1" ]; then
                REV_ARGS+=(--run-rev-study)
            fi
        fi

        run_preemptible python -u scripts/sample.py \
            --experiment "$CUR_EXP" \
            --seed "$SEED_VAL" \
            --manifest-json "$MANIFEST" \
            --sampler ddim \
            --steps "$STEPS" \
            --guidance-scale "$GUIDANCE_SCALE" \
            --num-samples "$NUM_SAMPLES" \
            --batch-size "$BATCH_SIZE" \
            --sweep-loads "" \
            --export-openimpala \
            "${REV_ARGS[@]}"
    done
}

run_arms() {
    echo "=== [Stage: arms] 3-Arm Coated Electrode Comparison (Step Budget=${MAX_TRAIN_STEPS}) ==="
    ARM_CFG=$(python -u scripts/evaluate.py --manifest-json "$MANIFEST" --print-campaign-arms arms)
    SPARSE_STR=$(echo "$ARM_CFG" | awk -F= '/^SPARSE=/{print $2}')
    FEWSHOT_STR=$(echo "$ARM_CFG" | awk -F= '/^FEWSHOT=/{print $2}')
    ORACLE_STR=$(echo "$ARM_CFG" | awk -F= '/^ORACLE=/{print $2}')
    HELDOUT_STR=$(echo "$ARM_CFG" | awk -F= '/^HELDOUT=/{print $2}')

    echo "  Held-out coated states          : $HELDOUT_STR"
    echo "  Arm A (coated_endpoints)        : $SPARSE_STR"
    echo "  Arm B (coated_plus_virgin)      : $FEWSHOT_STR"
    echo "  Arm C (all_coated_plus_virgin)  : $ORACLE_STR"

    read -r -a SPARSE_ARR <<< "$SPARSE_STR"
    read -r -a FEWSHOT_ARR <<< "$FEWSHOT_STR"
    read -r -a ORACLE_ARR <<< "$ORACLE_STR"

    train_and_sample_arm "${CAMPAIGN}_armA_sparse" "${SPARSE_ARR[@]}"
    train_and_sample_arm "${CAMPAIGN}_armB_fewshot" "${FEWSHOT_ARR[@]}"
    train_and_sample_arm "${CAMPAIGN}_armC_all" "${ORACLE_ARR[@]}"
}

arm_csv_for() {
    local arm_base="$1"
    if [ "${#SEED_ARR[@]}" -gt 1 ]; then
        local parts=()
        for sv in "${SEED_ARR[@]}"; do
            parts+=("${arm_base}_s${sv}")
        done
        (IFS=,; echo "${parts[*]}")
    else
        echo "$arm_base"
    fi
}

run_transport() {
    echo "=== [Stage: transport] Held-Out Evaluation, OpenImpala Transport & Newman ASR Sweep ==="
    ARM_CFG=$(python -u scripts/evaluate.py --manifest-json "$MANIFEST" --print-campaign-arms arms)
    HELDOUT_STR=$(echo "$ARM_CFG" | awk -F= '/^HELDOUT=/{print $2}')
    read -r -a HELDOUT_ARR <<< "$HELDOUT_STR"

    SPARSE_CSV=$(arm_csv_for "${CAMPAIGN}_armA_sparse")
    FEWSHOT_CSV=$(arm_csv_for "${CAMPAIGN}_armB_fewshot")
    ALL_CSV=$(arm_csv_for "${CAMPAIGN}_armC_all")

    OUT_EVAL="${POROUSDIFF_ROOT}/results/${CAMPAIGN}/evaluation"
    OUT_CLAMP="${POROUSDIFF_ROOT}/results/${CAMPAIGN}/clamping_sweep"

    OI_EVAL_ARGS=(--generate-openimpala-suite --export-real-openimpala --max-openimpala-per-method "${MAX_OPENIMPALA_PER_METHOD:-5}")
    OI_CLAMP_ARGS=()
    if [ "$HAS_OPENIMPALA" = "1" ] && [ "${RUN_OPENIMPALA:-1}" = "1" ]; then
        OI_EVAL_ARGS+=(--run-openimpala)
        OI_CLAMP_ARGS+=(--run-openimpala)
    fi

    run_preemptible python -u scripts/evaluate.py \
        --experiments \
            "coated_plus_virgin=${FEWSHOT_CSV}" \
            "coated_endpoints=${SPARSE_CSV}" \
            "all_coated_plus_virgin=${ALL_CSV}" \
        --data-root "$DATA_ROOT" \
        --out-dir "$OUT_EVAL" \
        --manifest-json "$MANIFEST" \
        --version "$VERSION" \
        --patch-size "$PATCH_SIZE" \
        --include-virtual-compression \
        --include-lagrangian-slab \
        --refine-strength "${REFINE_STRENGTH:-0.35}" \
        --heldout-states "${HELDOUT_ARR[@]}" \
        "${OI_EVAL_ARGS[@]}"

    if [ -f "${OUT_EVAL}/openimpala_transport_parity.csv" ]; then
        OI_CLAMP_ARGS+=(--openimpala-csv "${OUT_EVAL}/openimpala_transport_parity.csv")
    fi

    run_preemptible python -u scripts/clamping_sweep.py \
        --experiments \
            "coated_plus_virgin=${FEWSHOT_CSV}" \
            "coated_endpoints=${SPARSE_CSV}" \
            "all_coated_plus_virgin=${ALL_CSV}" \
        --data-root "$DATA_ROOT" \
        --out-dir "$OUT_CLAMP" \
        --manifest-json "$MANIFEST" \
        --version "$VERSION" \
        --patch-size "$PATCH_SIZE" \
        --dense-sweep-points "${DENSE_SWEEP_POINTS:-15}" \
        "${OI_CLAMP_ARGS[@]}"
}

echo "Started Staged Campaign ($STAGE): $(date -u)"
case "$STAGE" in
    check|gate0)
        run_check
        ;;
    gate1)
        run_check
        nvidia-smi
        run_gate1
        ;;
    loo|loo_virgin)
        run_check
        nvidia-smi
        run_loo
        ;;
    arms|gate2)
        run_check
        nvidia-smi
        run_arms
        ;;
    transport|gate3)
        nvidia-smi
        run_transport
        ;;
    all)
        run_check
        nvidia-smi
        run_gate1
        run_loo
        run_arms
        run_transport
        ;;
    *)
        echo "Unknown STAGE=${STAGE} (expected check|gate1|loo|arms|transport|all)" >&2
        exit 2
        ;;
esac
echo "Finished Staged Campaign ($STAGE): $(date -u)"
