#!/usr/bin/env bash
# Necessity check: PPO and RPO with the action std fixed at the same value (sigma_min = sigma_max).
# Groups: ppo (alpha 0), rpo (alpha 0.5, as in the paper), rposcaled (alpha scaled with sigma: 0.5 * sigma / 1.0).
# Run from the CleanRL root with the venv active:
#   source .venv/bin/activate && bash run_necessity.sh
#   RUN_GROUPS="ppo" bash run_necessity.sh      # one group per terminal
set -euo pipefail

ENV_ID="Pendulum-v1"
STEPS=1000000
SEEDS="${SEEDS:-1 2 3 4 5}"
RUN_GROUPS="${RUN_GROUPS:-ppo rposcaled rpo}"
SIGMA_FIX="${SIGMA_FIX:-0.1}"          # must match PREREG_ADDENDUM.md
SCRIPT="cleanrl/ppo_nec_continuous_action.py"
TAG=$(python -c "print(f'{float(\"$SIGMA_FIX\"):.2f}'.replace('.', ''))")   # 0.1 -> 010

mkdir -p results
MANIFEST="results/run_manifest_nec.csv"
[ -f "$MANIFEST" ] || echo "group,exp_name,seed,rpo_alpha,sigma_fixed,env_id,total_timesteps,script_sha256,host,start_utc,end_utc,wall_seconds,exit_code" > "$MANIFEST"
SHA=$(shasum -a 256 "$SCRIPT" | cut -d' ' -f1)
HOST=$(hostname)

for group in $RUN_GROUPS; do
  case "$group" in
    ppo) alpha=0.0 ;;
    rpo) alpha=0.5 ;;
    rposcaled) alpha=$(python -c "print(round(0.5 * float('$SIGMA_FIX') / 1.0, 4))") ;;
    *) echo "unknown group $group"; exit 1 ;;
  esac
  for seed in $SEEDS; do
    case "$group" in
      rposcaled) exp="nec_rpo_a$(python -c "print(f'{float(\"$alpha\"):.3f}'.replace('.', ''))")_fix${TAG}" ;;
      *) exp="nec_${group}_fix${TAG}" ;;
    esac
    echo "=== $exp seed=$seed alpha=$alpha sigma fixed at $SIGMA_FIX ==="
    start=$(date -u +%Y-%m-%dT%H:%M:%SZ); t0=$(date +%s)
    set +e
    python "$SCRIPT" --env-id "$ENV_ID" --total-timesteps "$STEPS" --seed "$seed" \
      --rpo-alpha "$alpha" --sigma-min "$SIGMA_FIX" --sigma-max "$SIGMA_FIX" --no-cuda --exp-name "$exp" \
      2>&1 | tee "results/${exp}__seed${seed}.log"
    code=${PIPESTATUS[0]}
    set -e
    end=$(date -u +%Y-%m-%dT%H:%M:%SZ); t1=$(date +%s)
    echo "$group,$exp,$seed,$alpha,$SIGMA_FIX,$ENV_ID,$STEPS,$SHA,$HOST,$start,$end,$((t1-t0)),$code" >> "$MANIFEST"
  done
done
echo "Done. Next: python export_tb.py --runs runs --include nec_ --out results/scalars_nec.csv"
echo "      python analyse_necessity.py --runs runs --csv results/scalars_nec.csv --mech-per-seed figures_mech/per_seed.csv --outdir figures_nec"
