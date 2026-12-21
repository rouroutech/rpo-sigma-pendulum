# Pre-registration addendum: necessity check (Pendulum-v1)

Fixed on 20 December 2026, after the sigma-floor study and before any run of this check.
This is an addition decided after seeing the sigma-floor results; it does not change
anything in PREREGISTRATION.md.

## Question
The sigma-floor study showed that keeping PPO's sigma high is enough to recover RPO's
advantage. This check asks the converse: if PPO and RPO have exactly the same, low sigma,
does RPO still beat PPO?

## A design issue found before the runs
RPO's perturbation z ~ U(-alpha, alpha) has a fixed size, so its effect on the PPO update depends
on alpha/sigma. In the first update epoch the mean log probability ratio is
E[log r] = -(alpha^2/3) / (2 sigma^2). With the paper's alpha = 0.5 this is -0.04 at sigma = 1.0
but -4.17 at sigma = 0.10 (alpha/sigma = 5), where most ratios fall far outside the clip range
(about 89% in a simulation of the first epoch). RPO's update would then be largely switched off,
and a small RPO-PPO difference could not be read as "the perturbation does not help".
So the check includes a group whose alpha is scaled with sigma, so that alpha/sigma = 0.5,
the ratio RPO has at the start of normal training (sigma = 1.0). This group is the primary test.
The paper's alpha = 0.5 is kept as a secondary group.

## Conditions
Pendulum-v1, 1,000,000 steps, seeds 1-5, CPU, CleanRL defaults otherwise.
Script: `cleanrl/ppo_nec_continuous_action.py`, a copy of the mech script with one addition,
`--sigma-max`. Setting `--sigma-min` and `--sigma-max` to the same value fixes sigma for the
whole run, in rollout and update.

| Group | rpo_alpha | alpha/sigma | sigma (fixed) | Role |
|---|---|---|---|---|
| nec_ppo_fix010 | 0 | 0 | 0.10 | baseline |
| nec_rpo_a0050_fix010 | 0.05 | 0.5 | 0.10 | primary RPO group |
| nec_rpo_fix010 | 0.5 | 5 | 0.10 | secondary: paper's alpha |

Why sigma = 0.10: well below the lowest floor tested (0.35, which already recovered most of
the gap) and above PPO's collapsed value (0.017), so both methods can still explore a little.

Unconstrained reference (sigma-floor study, same seeds, deterministic eval): mech_ppo -1015.7,
mech_rpo -141.1, gap 874.6. Thresholds below are rounded to one decimal and used as written.

## Metrics
Primary: deterministic evaluation return, exactly as in PREREGISTRATION.md.
Secondary: final training return (last 10% of steps).
Comparison: D = R_RPO - R_PPO, paired by seed (same seed means the same initialisation and the
same evaluation states), mean with 95% t-CI over the 5 pairs.
Update diagnostics for every group: mean clipfrac and approx_kl over training (reported only, no decision rule).
All 5 seeds of every group must complete; a missing or failed run is reported and the comparison uses the remaining pairs.

## Informativeness condition
The check is informative only if PPO fails at this sigma: nec_ppo_fix010's mean deterministic
return is below -578.4 (midpoint of unconstrained PPO and RPO). If not, report the check as
uninformative at this sigma and draw no conclusion about necessity.

## Hypothesis (primary group)
H3: for nec_rpo_a0050_fix010, D on the primary metric (deterministic evaluation return) is less
than half of the unconstrained gap (D < 437.3).
Rejected if the point estimate of D is at least 437.3. If the 95% CI of D includes 437.3, report the result as inconclusive.

## Interpretation
- H3 supported: with sigma held equal and low, and RPO's update working at its usual alpha/sigma,
  most of RPO's advantage disappears. Together with H1, RPO's advantage on Pendulum-v1 depends on
  maintaining sigma.
- H3 rejected: the mean perturbation gives an advantage even at equal sigma, so RPO is not only
  a way of keeping sigma high.
- The scaled group uses a smaller alpha than the paper. Its result is about the perturbation at the
  same relative size, not about alpha = 0.5 itself.
- Update-health rule: for each RPO group, take the mean clipfrac over all updates of a run, then the
  mean over the 5 seeds. A group's update counts as impaired if this value is at least 0.60, i.e.
  2 times that of unconstrained RPO in the sigma-floor study (mech_rpo, 0.300). RPO is the reference
  because its perturbation alone raises clipfrac well above PPO's (mech_ppo 0.101) when it works normally.
- Secondary group (alpha = 0.5): D is reported descriptively. If its update is impaired by the rule
  above, any result for it is attributed to a failed update (alpha much larger than sigma), not to
  the perturbation being ineffective.
- Primary group (alpha = 0.05): if its update is impaired by the rule above, H3 is still decided as
  written, but the result is reported as not cleanly separating the two explanations.
- Whether D excludes 0 is reported, but is not part of the decision.
- One fixed sigma only: conclusions hold for sigma = 0.10, not in general.

## Validity checks before the main runs
- With `--sigma-max 0`, the new script reproduces the mech script exactly
  (8,192 steps, seed 1, PPO and RPO alpha 0.5): IDENTICAL (2026-12-20, script sha256 de83ae37...23ef).
  PPO and RPO: 40/40 training episodes identical (max difference 0); the 20 deterministic and
  20 stochastic eval returns, final sigma, and the entropy, approx_kl, clipfrac, value/policy loss
  and sigma_effective curves also identical.
- With sigma fixed at 0.10: sigma_effective is 0.1 throughout and entropy is about -0.884: CONFIRMED
  (2026-12-20, same script, 8,192 steps, seed 1, all three groups). sigma_effective 0.1 at every update,
  entropy -0.8836 at every update (theory -0.8836); sigma_raw stays at 1.0, as expected with no gradient
  through the clamp. Clipfrac per update in these 4 updates, for information only (not training means,
  not used for the update-health rule): PPO 0.03-0.05; RPO alpha 0.05 0.36-0.38; RPO alpha 0.5 0.88-0.89.
  Unconstrained RPO (sigma = 1.0) in its first 4 updates: 0.34-0.37.

Drafted with help from Claude (Anthropic). The research decisions are the author's.
