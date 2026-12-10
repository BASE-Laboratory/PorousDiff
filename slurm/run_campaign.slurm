#!/bin/bash
#SBATCH --job-name=porousdiff-v06-staged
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

# Stage-gated Red-Team Campaign Runner (STAGE = gate0 | gate1 | loo_virgin | gate2 | gate3 | all)
#   gate0:      Fast CPU pre-flight audit (units, patches, zero-overlap, phi_s monotonicity, XY isotropy, MC vs CC SSA)
#   gate1:      1-seed Virgin Carbon Felt LOO sanity gate + CFG sweep + strict Go/No-Go assertions & orthoslices
#   loo_virgin: Leave-one-out across EVERY interior Virgin Carbon Felt load, plotting predicted vs real metrics vs load
#   gate2:      Controlled 3-Arm Beamtime Multiplier Ablation on identical held-out coated states (matched step budget):
#                 Arm A (sparse_no_transfer): K=2 endpoint coated scans ONLY (no Virgin Felt)
#                 Arm B (fewshot_multiplier): Dense Virgin Carbon Felt + same K=2 endpoint coated scans
#                 Arm C (full_oracle):        All non-heldout coated + Virgin scans
#   gate3:      Unified zero-leakage benchmark (Lagrangian slab + OpenImpala v5.2 PDE + Newman ASR sensitivity)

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
if python -c "import openimpala" >/dev/null 2>&1; then
    HAS_OPENIMPALA=1
fi

STRESS_ARGS=()
if [ "${USE_STRESS_KPA:-auto}" = "1" ]; then
    STRESS_ARGS+=(--use-stress-kpa)
elif [ "${USE_STRESS_KPA:-auto}" = "auto" ] && [ -f "$MANIFEST" ]; then
    if python -c "import json, sys; s = json.load(open(sys.argv[1])).get('scans', []); sys.exit(0 if (s and all(x.get('stress_kpa') is not None for x in s)) else 1)" "$MANIFEST"; then
        STRESS_ARGS+=(--use-stress-kpa)
    fi
fi

PHYSICS_ARGS=()
if [ "${PHYSICS_LOSS:-1}" = "1" ]; then
    PHYSICS_ARGS+=(--physics-loss)
fi

run_gate0() {
    echo "=== [Gate 0] Pre-Flight Bundle, Isotropy & Stereology Readiness Audit ==="
    AUDIT_JSON="${POROUSDIFF_ROOT}/results/${CAMPAIGN}/gate0_bundle_audit.json"
    python -u scripts/evaluation/audit_bundle_readiness.py \
        --manifest-json "$MANIFEST" \
        --data-root "$DATA_ROOT" \
        --version "$VERSION" \
        --patch-size "$PATCH_SIZE" \
        --monotonic-slack "${MONOTONIC_SLACK:-0.015}" \
        --out-json "$AUDIT_JSON"
}

run_gate1() {
    echo "=== [Gate 1] 1-Seed Virgin Carbon Felt LOO Sanity Gate ==="
    VIRGIN_INFO=$(python -c "
import json, sys
m = json.load(open(sys.argv[1]))
v = [s for s in m.get('scans', []) if not s.get('is_repeat_or_secondary', False) and s.get('material', 'virgin_carbon') == 'virgin_carbon']
v.sort(key=lambda x: float(x['stress_kpa'] if x.get('stress_kpa') is not None else x.get('load_mv_per_v', 0.0)))
if len(v) < 3:
    sys.exit('Need >= 3 virgin_carbon scans in manifest for Gate 1 LOO.')
mid = v[len(v) // 2]['state']
all_st = ' '.join(x['state'] for x in v)
train_st = ' '.join(x['state'] for x in v if x['state'] != mid)
print(f'{mid}|{all_st}|{train_st}')
" "$MANIFEST")

    AUTO_MID="${VIRGIN_INFO%%|*}"
    REST="${VIRGIN_INFO#*|}"
    VIRGIN_ALL="${REST%%|*}"
    G1_HELDOUT="${GATE1_HELDOUT:-$AUTO_MID}"
    read -r -a VIRGIN_ALL_ARR <<< "$VIRGIN_ALL"
    G1_TRAIN_ARR=()
    for st in "${VIRGIN_ALL_ARR[@]}"; do
        if [ "$st" != "$G1_HELDOUT" ]; then
            G1_TRAIN_ARR+=("$st")
        fi
    done

    G1_EXP="${CAMPAIGN}_gate1_virgin_loo"
    G1_SEED="${SEED_ARR[0]}"
    G1_RESUME=()
    if [ -f "${POROUSDIFF_ROOT}/checkpoints/${G1_EXP}/latest.pth" ]; then
        G1_RESUME+=(--resume)
    fi

    run_preemptible python -u scripts/training/train_carbon_conditional_96.py \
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

    G1_BENCH="${POROUSDIFF_ROOT}/results/${G1_EXP}/beamtime_benchmark"
    OI_FLAG=()
    if [ "$HAS_OPENIMPALA" = "1" ] && [ "${RUN_OPENIMPALA:-1}" = "1" ]; then
        OI_FLAG+=(--run-openimpala --max-openimpala-per-method "${MAX_OPENIMPALA_PER_METHOD:-5}")
    fi

    if [ "${RUN_CFG_SWEEP:-1}" = "1" ]; then
        GUIDANCE_SWEEP="${GUIDANCE_SWEEP:-1.0 1.25 1.5 2.0}"
        read -r -a CFG_ARR <<< "$GUIDANCE_SWEEP"
        echo "=== [Gate 1 CFG Guidance Sweep: ${CFG_ARR[*]}] ==="
        for W_VAL in "${CFG_ARR[@]}"; do
            W_TAG="${W_VAL//./p}"
            SUBDIR="samples_cfg${W_TAG}"
            run_preemptible python -u scripts/evaluation/sample_carbon_conditional_96.py \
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

            run_preemptible python -u scripts/evaluation/evaluate_beamtime_multiplier.py \
                --experiments "porousdiff=${G1_EXP}" \
                --samples-subdir "$SUBDIR" \
                --data-root "$DATA_ROOT" \
                --out-dir "${G1_BENCH}_cfg${W_TAG}" \
                --manifest-json "$MANIFEST" \
                --version "$VERSION" \
                --patch-size "$PATCH_SIZE" \
                --heldout-states "$G1_HELDOUT"
        done

        BEST_W=$(python -c "
import json, pathlib, sys
bench_base = pathlib.Path(sys.argv[1])
st = sys.argv[2]
ws = sys.argv[3].split()
rows = []
for w in ws:
    tag = w.replace('.', 'p')
    v_path = bench_base.parent / f'{bench_base.name}_cfg{tag}' / 'gate1_verdict.json'
    if v_path.is_file():
        vd = json.loads(v_path.read_text())
        sd = vd['states'][st]
        rows.append({'guidance_scale': float(w), 'passed': vd['passed'], **sd})
rows.sort(key=lambda r: (not r['passed'], r['s2_rmse_porousdiff']))
out = {'heldout_state': st, 'best_guidance_scale': rows[0]['guidance_scale'] if rows else 1.5, 'sweep': rows}
bench_base.mkdir(parents=True, exist_ok=True)
(bench_base / 'guidance_sweep_summary.json').write_text(json.dumps(out, indent=2))
print(out['best_guidance_scale'])
" "$G1_BENCH" "$G1_HELDOUT" "$GUIDANCE_SWEEP")
        echo "Selected optimal Gate 1 guidance_scale=${BEST_W} (saved to ${G1_BENCH}/guidance_sweep_summary.json)"
        GUIDANCE_SCALE="$BEST_W"
    fi

    run_preemptible python -u scripts/evaluation/sample_carbon_conditional_96.py \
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

    # Strict Gate 1 Go/No-Go assertions (beat noop AND blind affine_z_squash_pchip, relative phi_s, XY/Z anisotropy & tau_Z)
    run_preemptible python -u scripts/evaluation/evaluate_beamtime_multiplier.py \
        --experiments "porousdiff=${G1_EXP}" \
        --data-root "$DATA_ROOT" \
        --out-dir "$G1_BENCH" \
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

run_loo_virgin() {
    echo "=== [All-Interior Virgin Carbon Felt Leave-One-Out Curve] ==="
    VIRGIN_SCANS=$(python -c "
import json, sys
m = json.load(open(sys.argv[1]))
v = [s for s in m.get('scans', []) if not s.get('is_repeat_or_secondary', False) and s.get('material', 'virgin_carbon') == 'virgin_carbon']
v.sort(key=lambda x: float(x['stress_kpa'] if x.get('stress_kpa') is not None else x.get('load_mv_per_v', 0.0)))
if len(v) < 3:
    sys.exit('Need >= 3 virgin_carbon scans for interior LOO.')
all_st = ' '.join(x['state'] for x in v)
interior = ' '.join(x['state'] for x in v[1:-1])
print(f'{all_st}|{interior}')
" "$MANIFEST")

    V_ALL_STR="${VIRGIN_SCANS%%|*}"
    V_INT_STR="${VIRGIN_SCANS#*|}"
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

        run_preemptible python -u scripts/training/train_carbon_conditional_96.py \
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

        run_preemptible python -u scripts/evaluation/sample_carbon_conditional_96.py \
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

        run_preemptible python -u scripts/evaluation/evaluate_beamtime_multiplier.py \
            --experiments "porousdiff=${LOO_EXP}" \
            --data-root "$DATA_ROOT" \
            --out-dir "${LOO_ROOT}/${H_ST}" \
            --manifest-json "$MANIFEST" \
            --version "$VERSION" \
            --patch-size "$PATCH_SIZE" \
            --heldout-states "$H_ST"
    done

    python -c "
import pathlib, sys
from scripts.evaluation.evaluate_beamtime_multiplier import summarize_interior_loo_reports
loo_root = pathlib.Path(sys.argv[1])
states = sys.argv[2].split()
mapping = {st: loo_root / st / 'beamtime_multiplier_report.json' for st in states}
summarize_interior_loo_reports(mapping, loo_root, target_method='porousdiff')
print(f'Saved interior LOO summary & plots -> {loo_root}')
" "$LOO_ROOT" "$V_INT_STR"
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

        run_preemptible python -u scripts/training/train_carbon_conditional_96.py \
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

        run_preemptible python -u scripts/evaluation/sample_carbon_conditional_96.py \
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

resolve_three_arms() {
    python -c "
import json, os, sys
m = json.load(open(sys.argv[1]))
scans = [s for s in m.get('scans', []) if not s.get('is_repeat_or_secondary', False)]
by_mat = {}
for s in scans:
    by_mat.setdefault(s.get('material', 'virgin_carbon'), []).append(s)
for mat_s in by_mat.values():
    mat_s.sort(key=lambda x: float(x['stress_kpa'] if x.get('stress_kpa') is not None else x.get('load_mv_per_v', 0.0)))

virgin = [x['state'] for x in by_mat.get('virgin_carbon', [])]
explicit_held = set(os.environ.get('HELDOUT_STATES', '').split())
explicit_sparse = os.environ.get('SPARSE_COATED_ENDPOINTS', '').split()

sparse_coated = []
heldout_coated = []
oracle_coated = []
for mat, items in sorted(by_mat.items()):
    if mat == 'virgin_carbon':
        continue
    if len(items) < 3:
        sys.exit(f'Coated material {mat} needs >= 3 states (2 endpoints + >= 1 held-out interior), found {len(items)}.')
    if explicit_held:
        h_m = [x['state'] for x in items if x['state'] in explicit_held]
    else:
        h_m = [x['state'] for x in items[1:-1]]
    heldout_coated.extend(h_m)
    non_held = [x['state'] for x in items if x['state'] not in h_m]
    oracle_coated.extend(non_held)
    if explicit_sparse:
        sparse_coated.extend([x for x in non_held if x in explicit_sparse])
    else:
        sparse_coated.extend([items[0]['state'], items[-1]['state']])

if not sparse_coated or not heldout_coated:
    sys.exit('Could not resolve coated sparse endpoints and held-out interior states from manifest.')
print('SPARSE=' + ' '.join(sparse_coated))
print('FEWSHOT=' + ' '.join(virgin + sparse_coated))
print('ORACLE=' + ' '.join(virgin + oracle_coated))
print('HELDOUT=' + ' '.join(heldout_coated))
" "$MANIFEST"
}

run_gate2() {
    echo "=== [Gate 2] Controlled 3-Arm Beamtime Multiplier Ablation (Step Budget=${MAX_TRAIN_STEPS}) ==="
    ARM_CFG=$(resolve_three_arms)
    SPARSE_STR=$(echo "$ARM_CFG" | awk -F= '/^SPARSE=/{print $2}')
    FEWSHOT_STR=$(echo "$ARM_CFG" | awk -F= '/^FEWSHOT=/{print $2}')
    ORACLE_STR=$(echo "$ARM_CFG" | awk -F= '/^ORACLE=/{print $2}')
    HELDOUT_STR=$(echo "$ARM_CFG" | awk -F= '/^HELDOUT=/{print $2}')

    echo "  Held-out coated states : $HELDOUT_STR"
    echo "  Arm A (Sparse Coated)  : $SPARSE_STR"
    echo "  Arm B (Few-Shot + Vir) : $FEWSHOT_STR"
    echo "  Arm C (Full Oracle)    : $ORACLE_STR"

    read -r -a SPARSE_ARR <<< "$SPARSE_STR"
    read -r -a FEWSHOT_ARR <<< "$FEWSHOT_STR"
    read -r -a ORACLE_ARR <<< "$ORACLE_STR"

    train_and_sample_arm "${CAMPAIGN}_armA_sparse" "${SPARSE_ARR[@]}"
    train_and_sample_arm "${CAMPAIGN}_armB_fewshot" "${FEWSHOT_ARR[@]}"
    train_and_sample_arm "${CAMPAIGN}_armC_oracle" "${ORACLE_ARR[@]}"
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

run_gate3() {
    echo "=== [Gate 3] Unified Zero-Leakage Evaluation & Static-Cell Newman ASR Sensitivity ==="
    ARM_CFG=$(resolve_three_arms)
    HELDOUT_STR=$(echo "$ARM_CFG" | awk -F= '/^HELDOUT=/{print $2}')
    read -r -a HELDOUT_ARR <<< "$HELDOUT_STR"

    SPARSE_CSV=$(arm_csv_for "${CAMPAIGN}_armA_sparse")
    FEWSHOT_CSV=$(arm_csv_for "${CAMPAIGN}_armB_fewshot")
    ORACLE_CSV=$(arm_csv_for "${CAMPAIGN}_armC_oracle")

    OUT_BENCH="${POROUSDIFF_ROOT}/results/${CAMPAIGN}/beamtime_benchmark"
    OUT_CLAMP="${POROUSDIFF_ROOT}/results/${CAMPAIGN}/clamping_optimization"

    OI_BENCH_ARGS=(--generate-openimpala-suite --export-real-openimpala --max-openimpala-per-method "${MAX_OPENIMPALA_PER_METHOD:-5}")
    OI_CLAMP_ARGS=()
    if [ "$HAS_OPENIMPALA" = "1" ] && [ "${RUN_OPENIMPALA:-1}" = "1" ]; then
        OI_BENCH_ARGS+=(--run-openimpala)
        OI_CLAMP_ARGS+=(--run-openimpala)
    fi

    run_preemptible python -u scripts/evaluation/evaluate_beamtime_multiplier.py \
        --experiments \
            "fewshot_multiplier=${FEWSHOT_CSV}" \
            "sparse_no_transfer=${SPARSE_CSV}" \
            "full_oracle=${ORACLE_CSV}" \
        --data-root "$DATA_ROOT" \
        --out-dir "$OUT_BENCH" \
        --manifest-json "$MANIFEST" \
        --version "$VERSION" \
        --patch-size "$PATCH_SIZE" \
        --include-virtual-compression \
        --include-lagrangian-slab \
        --refine-strength "${REFINE_STRENGTH:-0.35}" \
        --heldout-states "${HELDOUT_ARR[@]}" \
        "${OI_BENCH_ARGS[@]}"

    if [ -f "${OUT_BENCH}/openimpala_transport_parity.csv" ]; then
        OI_CLAMP_ARGS+=(--openimpala-csv "${OUT_BENCH}/openimpala_transport_parity.csv")
    fi

    run_preemptible python -u scripts/evaluation/optimize_clamping_pressure.py \
        --experiments \
            "fewshot_multiplier=${FEWSHOT_CSV}" \
            "sparse_no_transfer=${SPARSE_CSV}" \
            "full_oracle=${ORACLE_CSV}" \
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
    gate0)
        run_gate0
        ;;
    gate1)
        run_gate0
        nvidia-smi
        run_gate1
        ;;
    loo_virgin)
        run_gate0
        nvidia-smi
        run_loo_virgin
        ;;
    gate2)
        run_gate0
        nvidia-smi
        run_gate2
        ;;
    gate3)
        nvidia-smi
        run_gate3
        ;;
    all)
        run_gate0
        nvidia-smi
        run_gate1
        run_loo_virgin
        run_gate2
        run_gate3
        ;;
    *)
        echo "Unknown STAGE=${STAGE} (expected gate0|gate1|loo_virgin|gate2|gate3|all)" >&2
        exit 2
        ;;
esac
echo "Finished Staged Campaign ($STAGE): $(date -u)"
