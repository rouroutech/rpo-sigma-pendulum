# Running the sigma-floor study (instructions for whoever runs it)

All commands run from the CleanRL root with the venv active: `source .venv/bin/activate`.
Stop after step 3 and wait for the user to confirm the numbers before step 4.

## 0. Put the files in place
| File | Where |
|---|---|
| `ppo_mech_continuous_action.py` | `cleanrl/` (next to `ppo_continuous_action.py`) |
| `choose_sigma_min.py`, `run_mech.sh`, `check_equivalence.py`, `analyse_mech.py`, `export_tb.py` | repo root (replace the old `export_tb.py`; the new one also exports sigma) |
| `PREREGISTRATION.md`, `HOWTO_mech.md` | repo root |

Review the diff: `diff cleanrl/ppo_continuous_action.py cleanrl/ppo_mech_continuous_action.py`.
Every change should be marked `# MECH` or sit inside a block that starts with one.

## 1. Smoke test (about 1 minute)
```
python cleanrl/ppo_mech_continuous_action.py --env-id Pendulum-v1 --total-timesteps 8192 --seed 1 --sigma-min 0.3 --no-cuda --exp-name smoke_mech
```
It should print `eval: deterministic ..., stochastic ...` and write
`runs/Pendulum-v1__smoke_mech__1__*/eval_summary.json`. Check in TensorBoard or the CSV that
`charts/sigma_effective` never goes below 0.3. Then move the run into `runs_smoke/`.

## 2. Quick equivalence check (4 runs of 8,192 steps, a few minutes)
```
python cleanrl/ppo_continuous_action.py      --env-id Pendulum-v1 --total-timesteps 8192 --seed 1 --no-cuda --exp-name eq_ppo_orig
python cleanrl/ppo_mech_continuous_action.py --env-id Pendulum-v1 --total-timesteps 8192 --seed 1 --no-cuda --exp-name eq_ppo_mech
python cleanrl/rpo_continuous_action.py      --env-id Pendulum-v1 --total-timesteps 8192 --seed 1 --rpo-alpha 0.5 --no-cuda --exp-name eq_rpo_orig
python cleanrl/ppo_mech_continuous_action.py --env-id Pendulum-v1 --total-timesteps 8192 --seed 1 --rpo-alpha 0.5 --no-cuda --exp-name eq_rpo_mech
python check_equivalence.py runs/Pendulum-v1__eq_ppo_orig__1__* runs/Pendulum-v1__eq_ppo_mech__1__*
python check_equivalence.py runs/Pendulum-v1__eq_rpo_orig__1__* runs/Pendulum-v1__eq_rpo_mech__1__*
```
Both comparisons should print IDENTICAL. Move the four eq_ runs into `runs_smoke/`.
Log all of these in the Run log as smoke/check runs.

## 3. Choose the thresholds (from all five seeds of the finished reproduction)
```
python choose_sigma_min.py --csv results/scalars.csv --out configs/sigma_min.json
```
Copy sigma_ref, the three sigma_min values, PPO's late sigma and the step-2 results into
PREREGISTRATION.md. **Stop here and show the user the numbers.**

## 4. After the user confirms: commit PREREGISTRATION.md, then run (25 runs, about 2.5 h; about 1.25 h in two terminals)
Terminal A: `RUN_GROUPS="ppo rpo" bash run_mech.sh`
Terminal B: `RUN_GROUPS="floor025 floor050 floor100" bash run_mech.sh`
Keep the Mac awake (`caffeinate -i` in a third terminal). Running two at once makes each
run a little slower; `results/run_manifest_mech.csv` records the real times.

## 5. Export, check, analyse
```
python export_tb.py --runs runs --include mech_ --out results/scalars_mech.csv
for s in 1 2 3 4 5; do
  python check_equivalence.py runs/Pendulum-v1__ppo_1m__${s}__* runs/Pendulum-v1__mech_ppo__${s}__*
  python check_equivalence.py runs/Pendulum-v1__rpo_1m__${s}__* runs/Pendulum-v1__mech_rpo__${s}__*
done
python analyse_mech.py --runs runs --csv results/scalars_mech.csv --outdir figures_mech
```
Outputs in `figures_mech/`: `group_summary.csv`, `gap_closure.csv`, `per_seed.csv`,
`return_curves.pdf`, `sigma_curves.pdf`, `eval_det_per_seed.pdf`, `dose_response.pdf`.
