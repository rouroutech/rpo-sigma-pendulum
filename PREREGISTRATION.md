# Pre-registration: sigma-floor study (Pendulum-v1)

Fixed on 6 December 2026, before any floor run was trained.

## Question
How much of RPO's return advantage over PPO on Pendulum-v1 is recovered by keeping
PPO's action standard deviation above a fixed floor, and how does this depend on the floor level?

## Background from the reproduction (5 seeds per algorithm)
- Final training return (mean of the last 10% of steps, 95% t-CI):
  RPO -153.0 +/- 5.6, PPO -1009.0 +/- 202.5.
- sigma = exp(H - 1.419), where H is the logged entropy. Both start at sigma = 1.
  Late training: PPO 0.017 (0.013-0.023); RPO 1.42 (1.28-1.60).
- ent_coef = 0 (CleanRL default), so RPO's higher sigma is not caused by an entropy bonus.
- RPO perturbs the mean only in the update; rollout actions come from the unperturbed policy.
- So far this only shows that high sigma and high return occur together. This study tests
  whether keeping sigma high is enough to recover the advantage.

## Conditions
Pendulum-v1, 1,000,000 steps, seeds 1-5, CPU, CleanRL defaults otherwise.
All groups use `cleanrl/ppo_mech_continuous_action.py`.

| Group | rpo_alpha | sigma_min |
|---|---|---|
| mech_ppo | 0 | none |
| mech_rpo | 0.5 | none |
| mech_floor025 | 0 | 0.35 |
| mech_floor050 | 0 | 0.71 |
| mech_floor100 | 0 | 1.42 |

- sigma_ref = 1.42: the mean over the five rpo_1m seeds (1.60, 1.40, 1.28, 1.43, 1.41) of
  exp(H - 0.5 ln(2*pi*e)), with H averaged over each run's last 20 updates (`choose_sigma_min.py`).
  The levels are 0.25x, 0.5x and 1.0x sigma_ref. 0.25 x 1.42 rounds to 0.35 in floating point;
  the script output is used as is.
- Floor: `clamp(log_std, min=log(sigma_min))`, used for both rollout sampling and the update.
  No gradient passes below the floor, so once sigma reaches sigma_min it stays there.
  For floor100, sigma_min (1.42) is above the initial sigma (1.0), so sigma is constant at 1.42
  throughout, whereas RPO's sigma rises gradually from 1.0. The floor groups match RPO's
  late-training sigma level, not its trajectory; this is a limitation.
- Reference for discussion: the standard deviation of the RPO perturbation is alpha/sqrt(3) = 0.29.

## Metrics
1. Primary: deterministic evaluation return. After training, 20 episodes with action = mu,
   observation normalisation frozen at the training run's final statistics,
   eval seeds 10000 + 100*seed + i. Applied to all five groups.
2. Secondary: final training return (last 10% of steps), which includes exploration noise.
3. Secondary: stochastic evaluation return (same episodes, sampled actions).
4. Diagnostics: raw and effective sigma during training; fraction of updates with the floor active.

Gap closure: G = (R_floor - R_PPO) / (R_RPO - R_PPO), with a 95% percentile bootstrap CI
over seeds (10,000 resamples, bootstrap seed 0).

## Hypotheses
- H1: for floor100, G on the primary metric is at least 0.5. Rejected if the point estimate
  is below 0.5; inconclusive if the CI includes 0.5.
- H2: on the primary metric, return does not decrease from PPO (no floor) to 0.35, 0.71
  and 1.42. Rejected if any step decreases with non-overlapping 95% CIs.

## Interpretation
- High G: keeping sigma at RPO's level recovers most of the advantage in this setting.
  This does not show that RPO works only through sigma.
- Low G: the floors tested do not explain the gap. Check first that the floor was active
  and that sigma matched RPO's level. A low G alone does not prove that the mean
  perturbation has its own causal effect.
- Why RPO's sigma rises above its starting value is not tested here and is discussed only as a hypothesis.

## Validity checks
- Done (8,192 steps, seed 1): the mech script reproduces the original scripts exactly.
  PPO and RPO: 40/40 episodes identical (max difference 0); entropy, approx_kl, value loss
  and policy loss also identical.
- Done: smoke test with sigma_min = 1.5. Effective sigma held at 1.5 and the entropy (1.8244)
  matched theory.
- These checks ran on the script before a comment-only header change; the change is
  confirmed by diff and recorded in results/provenance.txt.
- After the main runs: compare mech_ppo with ppo_1m and mech_rpo with rpo_1m for every seed
  at 1M steps. If any differ, report this and keep the two sets of baseline numbers separate.

Drafted with help from Claude (Anthropic). The research decisions are the author's.
