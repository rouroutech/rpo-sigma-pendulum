# Running the necessity check

From the CleanRL root, venv active (`source .venv/bin/activate`), lid open and on power.
Stop after step 2 and wait for the user before step 3.

## 0. Files
| File | Where |
|---|---|
| `ppo_nec_continuous_action.py` | `cleanrl/` |
| `run_necessity.sh`, `analyse_necessity.py`, `PREREG_ADDENDUM.md`, `HOWTO_nec.md` | repo root |

Check: `diff cleanrl/ppo_mech_continuous_action.py cleanrl/ppo_nec_continuous_action.py`
should show only the header comment and lines marked `# NEC`.

## 1. Equivalence with the mech script (`--sigma-max 0`), 8,192 steps, seed 1
```
python cleanrl/ppo_mech_continuous_action.py --env-id Pendulum-v1 --total-timesteps 8192 --seed 1 --no-cuda --exp-name eqn_ppo_mech
python cleanrl/ppo_nec_continuous_action.py  --env-id Pendulum-v1 --total-timesteps 8192 --seed 1 --no-cuda --exp-name eqn_ppo_nec
python cleanrl/ppo_mech_continuous_action.py --env-id Pendulum-v1 --total-timesteps 8192 --seed 1 --rpo-alpha 0.5 --no-cuda --exp-name eqn_rpo_mech
python cleanrl/ppo_nec_continuous_action.py  --env-id Pendulum-v1 --total-timesteps 8192 --seed 1 --rpo-alpha 0.5 --no-cuda --exp-name eqn_rpo_nec
python check_equivalence.py runs/Pendulum-v1__eqn_ppo_mech__1__* runs/Pendulum-v1__eqn_ppo_nec__1__*
python check_equivalence.py runs/Pendulum-v1__eqn_rpo_mech__1__* runs/Pendulum-v1__eqn_rpo_nec__1__*
```
Both should print IDENTICAL.

## 2. Check that sigma is fixed (8,192 steps)
```
python cleanrl/ppo_nec_continuous_action.py --env-id Pendulum-v1 --total-timesteps 8192 --seed 1 --sigma-min 0.1 --sigma-max 0.1 --no-cuda --exp-name smoke_nec
```
`charts/sigma_effective` should be exactly 0.1 throughout and `losses/entropy` about
0.5*ln(2*pi*e) + ln(0.1) = -0.884. Move all eqn_ and smoke_ runs to `runs_smoke/`, record
the results in PREREG_ADDENDUM.md and provenance.txt, then **stop and report to the user**.

## 3. After the user has archived PREREG_ADDENDUM.md (15 runs; about 50 min in two terminals)
Terminal A: `RUN_GROUPS="ppo rpo" bash run_necessity.sh`
Terminal B: `RUN_GROUPS="rposcaled" bash run_necessity.sh`
(rposcaled = RPO with alpha 0.05, so alpha/sigma = 0.5; exp-name nec_rpo_a0050_fix010.)

## 4. Export and analyse
```
python export_tb.py --runs runs --include nec_ --out results/scalars_nec.csv
python analyse_necessity.py --runs runs --csv results/scalars_nec.csv --mech-per-seed figures_mech/per_seed.csv --outdir figures_nec
```
Outputs: `figures_nec/necessity_summary.csv`, `per_seed.csv`, `update_diagnostics.csv`,
`fixed_sigma_curves.pdf`, plus the printed informativeness check and H3 decision.
