#!/usr/bin/env bash
# Baseline reproduction: PPO vs RPO on Pendulum-v1 (RPO paper, Fig. 3 / Fig. 7).
# Run from the root of your CleanRL clone:  bash run_pendulum.sh
# Every run gets the same budget and the same seeds; only the script differs.
set -euo pipefail

ENV_ID="Pendulum-v1"
STEPS=1000000            # matched budget for both algorithms
SEEDS="2 3 4 5"          # seed 1 already done by hand; brief asks for >=3, the paper used 10
ALGOS="ppo_continuous_action rpo_continuous_action"
RPO_ALPHA=0.5            # paper default, same as your seed-1 run

mkdir -p results
MANIFEST="results/run_manifest.csv"
if [ ! -f "$MANIFEST" ]; then
  echo "algo,seed,env_id,total_timesteps,cleanrl_commit,python,torch,gymnasium,host,start_utc,end_utc,wall_seconds,exit_code" > "$MANIFEST"
fi

COMMIT=$(git rev-parse HEAD 2>/dev/null || echo "unknown-zip-download")
PYV=$(python -c "import platform;print(platform.python_version())")
TORCHV=$(python -c "import torch;print(torch.__version__)")
GYMV=$(python -c "import gymnasium;print(gymnasium.__version__)")
HOST=$(hostname)

# Sanity check: the two scripts should differ only in the RPO perturbation.
diff cleanrl/ppo_continuous_action.py cleanrl/rpo_continuous_action.py > results/ppo_vs_rpo.diff || true
echo "Saved script diff to results/ppo_vs_rpo.diff - check it before trusting the comparison."

for algo in $ALGOS; do
  for seed in $SEEDS; do
    echo "=== $algo seed=$seed ==="
    start=$(date -u +%Y-%m-%dT%H:%M:%SZ); t0=$(date +%s)
    set +e
    short=${algo%%_*}               # ppo / rpo
    extra=""
    [ "$short" = "rpo" ] && extra="--rpo-alpha $RPO_ALPHA"
    # same flags and exp-name as your seed-1 runs, so all seeds group together
    python "cleanrl/${algo}.py" \
      --env-id "$ENV_ID" \
      --total-timesteps "$STEPS" \
      --seed "$seed" \
      $extra \
      --no-cuda \
      --exp-name "${short}_1m" 2>&1 | tee "results/${short}_1m__seed${seed}.log"
    code=${PIPESTATUS[0]}
    set -e
    end=$(date -u +%Y-%m-%dT%H:%M:%SZ); t1=$(date +%s)
    echo "$algo,$seed,$ENV_ID,$STEPS,$COMMIT,$PYV,$TORCHV,$GYMV,$HOST,$start,$end,$((t1-t0)),$code" >> "$MANIFEST"
  done
done
echo "Done. TensorBoard logs are in runs/; next run (from the repo root): python export_tb.py --runs runs --include _1m --out results/scalars.csv"
