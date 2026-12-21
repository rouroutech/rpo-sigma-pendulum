#!/usr/bin/env bash
# Mechanism study: PPO, RPO and PPO with three sigma floors, seeds 1-5, matched 1M-step budget.
# All four groups use ppo_mech_continuous_action.py, so every run gets the same final evaluation.
# Run from the CleanRL root with the venv active:
#   source .venv/bin/activate && bash run_mech.sh            # all groups
#   RUN_GROUPS="ppo rpo" bash run_mech.sh                        # a subset (e.g. two terminals)
set -euo pipefail

ENV_ID="Pendulum-v1"
STEPS=1000000
SEEDS="${SEEDS:-1 2 3 4 5}"
RUN_GROUPS="${RUN_GROUPS:-ppo rpo floor025 floor050 floor100}"
SIGMA_CFG="configs/sigma_min.json"
SCRIPT="cleanrl/ppo_mech_continuous_action.py"

[ -f "$SIGMA_CFG" ] || { echo "missing $SIGMA_CFG - run choose_sigma_min.py first"; exit 1; }
sigma_of() { python -c "import json;print(json.load(open('$SIGMA_CFG'))['sigma_min']['$1'])"; }

mkdir -p results
MANIFEST="results/run_manifest_mech.csv"
[ -f "$MANIFEST" ] || echo "group,exp_name,seed,rpo_alpha,sigma_min,env_id,total_timesteps,script_sha256,host,start_utc,end_utc,wall_seconds,exit_code" > "$MANIFEST"
SHA=$(shasum -a 256 "$SCRIPT" | cut -d' ' -f1)
HOST=$(hostname)

for group in $RUN_GROUPS; do
  case "$group" in
    ppo)   alpha=0.0; smin=0.0 ;;
    rpo)   alpha=0.5; smin=0.0 ;;
    floor*) alpha=0.0; smin=$(sigma_of "$group") ;;
    *) echo "unknown group $group"; exit 1 ;;
  esac
  for seed in $SEEDS; do
    exp="mech_${group}"
    echo "=== $exp seed=$seed alpha=$alpha sigma_min=$smin ==="
    start=$(date -u +%Y-%m-%dT%H:%M:%SZ); t0=$(date +%s)
    set +e
    python "$SCRIPT" --env-id "$ENV_ID" --total-timesteps "$STEPS" --seed "$seed" \
      --rpo-alpha "$alpha" --sigma-min "$smin" --no-cuda --exp-name "$exp" \
      2>&1 | tee "results/${exp}__seed${seed}.log"
    code=${PIPESTATUS[0]}
    set -e
    end=$(date -u +%Y-%m-%dT%H:%M:%SZ); t1=$(date +%s)
    echo "$group,$exp,$seed,$alpha,$smin,$ENV_ID,$STEPS,$SHA,$HOST,$start,$end,$((t1-t0)),$code" >> "$MANIFEST"
  done
done
echo "Done. Next: python export_tb.py --runs runs --include mech_ --out results/scalars_mech.csv"
echo "      python analyse_mech.py --runs runs --csv results/scalars_mech.csv --outdir figures_mech"
