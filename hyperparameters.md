# Hyperparameters (all experiments, Pendulum-v1)

Every run uses CleanRL's defaults for `ppo_continuous_action.py` at commit fe8d8a03, except the
values in the second table. The full set for each experiment is in `configs/<experiment>.json`.
Checked by parsing each script's `Args` dataclass: no argument other than those in Table 2 differs
from the default.

## Table 1. Shared settings

| Setting | Value |
|---|---|
| Environment | Pendulum-v1 (Gymnasium 0.29.1), 1 environment |
| Training budget | 1,000,000 steps requested; 999,424 trained (488 iterations × 2,048) |
| Rollout length (num_steps) | 2,048 |
| Minibatches / minibatch size | 32 / 64 |
| Update epochs | 10 |
| Optimiser | Adam, learning rate 3 × 10⁻⁴, eps 1 × 10⁻⁵, linear annealing to 0 |
| Discount γ | 0.99 |
| GAE λ | 0.95 |
| Clip coefficient ε | 0.2 (policy and value function) |
| Advantage normalisation | on (per minibatch) |
| Entropy coefficient | 0.0 |
| Value loss coefficient | 0.5 |
| Max gradient norm | 0.5 |
| Target KL | none |
| Actor | MLP 64-64, tanh; orthogonal init (gain √2, output layer 0.01) |
| Critic | MLP 64-64, tanh; orthogonal init (gain √2, output layer 1.0) |
| Action std | state-independent log σ parameter, initialised to 0 (σ = 1.0) |
| Observation processing | running normalisation, clipped to [−10, 10] |
| Reward processing | normalised by running return std (γ = 0.99), clipped to [−10, 10] |
| Action processing | clipped to the action bounds [−2, 2] |
| Seeds | 1, 2, 3, 4, 5 |
| Device | CPU (--no-cuda), torch_deterministic on |
| Final evaluation (mech and nec scripts) | 20 deterministic + 20 stochastic episodes, env seeds 10000 + 100·seed + i, frozen observation statistics, raw returns |

## Table 2. Settings that differ between experiments

| Experiment | Script | rpo_alpha | sigma_min | sigma_max |
|---|---|---|---|---|
| ppo_1m | ppo_continuous_action.py (original) | n/a | n/a | n/a |
| rpo_1m | rpo_continuous_action.py (original) | 0.5 | n/a | n/a |
| mech_ppo | ppo_mech_continuous_action.py | 0 | 0 (off) | n/a |
| mech_rpo | ppo_mech_continuous_action.py | 0.5 | 0 (off) | n/a |
| mech_floor025 | ppo_mech_continuous_action.py | 0 | 0.35 | n/a |
| mech_floor050 | ppo_mech_continuous_action.py | 0 | 0.71 | n/a |
| mech_floor100 | ppo_mech_continuous_action.py | 0 | 1.42 | n/a |
| nec_ppo_fix010 | ppo_nec_continuous_action.py | 0 | 0.10 | 0.10 |
| nec_rpo_a0050_fix010 | ppo_nec_continuous_action.py | 0.05 | 0.10 | 0.10 |
| nec_rpo_fix010 | ppo_nec_continuous_action.py | 0.5 | 0.10 | 0.10 |

The three floors are 0.25, 0.5 and 1.0 × σ_ref = 1.42 (configs/sigma_min.json, from choose_sigma_min.py).
No hyperparameter was tuned for any group; all groups had the same (zero) tuning effort.
