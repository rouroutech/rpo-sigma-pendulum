"""Analysis for the necessity check (PPO vs RPO at the same fixed sigma).

D = R_RPO - R_PPO per seed (paired: same seed => same initialisation and same eval states),
compared with the unconstrained gap from the mechanism study (mech_rpo - mech_ppo).

Usage: python analyse_necessity.py --runs runs --csv results/scalars_nec.csv \
           --mech-per-seed figures_mech/per_seed.csv --outdir figures_nec
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}

p = argparse.ArgumentParser()
p.add_argument("--runs", default="runs")
p.add_argument("--csv", default="results/scalars_nec.csv")
p.add_argument("--mech-per-seed", default="figures_mech/per_seed.csv")
p.add_argument("--outdir", default="figures_nec")
p.add_argument("--final-frac", type=float, default=0.1)
args = p.parse_args()
out = Path(args.outdir); out.mkdir(parents=True, exist_ok=True)


def tci(x):
    x = np.asarray(x, float)
    return x.mean(), (T95.get(len(x) - 1, np.nan) * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan)


# per-seed results of the fixed-sigma runs
rows = []
for f in sorted(Path(args.runs).glob("*nec_*/eval_summary.json")):
    j = json.loads(f.read_text())
    rows.append({"exp": j["exp_name"], "seed": j["seed"], "rpo_alpha": j["rpo_alpha"],
                 "sigma_fixed": j["sigma_max"], "final_step": j["final_global_step"],
                 "eval_det": j["eval_deterministic_mean"], "eval_sto": j["eval_stochastic_mean"],
                 "sigma_eff_final": j["final_sigma_effective"]})
nec = pd.DataFrame(rows)
if nec.empty:
    raise SystemExit("no eval_summary.json under runs/*nec_*")
df = pd.read_csv(args.csv)
tr = []
for (exp, seed), g in df[df.tag == "charts/episodic_return"].groupby(["algo", "seed"]):
    cut = g.step.max() * (1 - args.final_frac)
    tr.append({"exp": exp, "seed": seed, "train_final": g[g.step >= cut].value.mean()})
nec = nec.merge(pd.DataFrame(tr), on=["exp", "seed"], how="left").sort_values(["exp", "seed"])
nec.to_csv(out / "per_seed.csv", index=False)
if nec.final_step.nunique() > 1:
    print("WARNING: runs ended at different steps")
if (abs(nec.sigma_eff_final - nec.sigma_fixed) > 1e-4).any():
    print("WARNING: effective sigma differs from the fixed value in some runs")

ppo_exp = [e for e in nec.exp.unique() if e.startswith("nec_ppo")][0]
rpo_exps = sorted(e for e in nec.exp.unique() if e.startswith("nec_rpo"))
alpha_of = nec.groupby("exp").rpo_alpha.first()
mech = pd.read_csv(args.mech_per_seed)

# update-health diagnostics: mean over all updates of clipfrac and approx_kl, per group
diag = []
for tag in ["losses/clipfrac", "losses/approx_kl"]:
    d = df[df.tag == tag]
    for (exp, seed), g in d.groupby(["algo", "seed"]):
        diag.append({"exp": exp, "seed": seed, "tag": tag, "mean": g.value.mean()})
diag = pd.DataFrame(diag)
if not diag.empty:
    dg = diag.groupby(["exp", "tag"])["mean"].agg(["mean", "std", "count"]).reset_index()
    dg.to_csv(out / "update_diagnostics.csv", index=False)
    print("Update diagnostics (mean over training; then mean/std over seeds):")
    print(dg.round(4).to_string(index=False))
    # pre-registered rule: impaired if clipfrac >= 2 x unconstrained RPO's (mech_rpo, 0.300) = 0.60
    CLIP_REF, CLIP_THR = 0.300, 0.60
    cf = dg[dg.tag == "losses/clipfrac"].set_index("exp")["mean"]
    for e in rpo_exps:
        if e in cf.index:
            print(f"clipfrac {e} = {cf[e]:.3f} (reference mech_rpo {CLIP_REF}, threshold {CLIP_THR}) -> "
                  + ("IMPAIRED update" if cf[e] >= CLIP_THR else "update not impaired"))
    print()

summary = []
for rpo_exp in rpo_exps:
  for m in ["eval_det", "train_final"]:
    a = nec[nec.exp == ppo_exp].set_index("seed")[m]
    b = nec[nec.exp == rpo_exp].set_index("seed")[m]
    seeds = sorted(set(a.index) & set(b.index))
    d = (b.loc[seeds] - a.loc[seeds]).to_numpy()
    mp = mech[mech.exp == "mech_ppo"].set_index("seed")[m]
    mr = mech[mech.exp == "mech_rpo"].set_index("seed")[m]
    gap_unc = (mr - mp).mean()
    dm, dci = tci(d)
    pm, pci = tci(a.loc[seeds]); rm, rci = tci(b.loc[seeds])
    summary.append({"rpo_group": rpo_exp, "rpo_alpha": alpha_of[rpo_exp],
                    "metric": m, "sigma_fixed": nec.sigma_fixed.iloc[0], "n_pairs": len(seeds),
                    "PPO_fixed_mean": pm, "PPO_fixed_ci95": pci, "RPO_fixed_mean": rm, "RPO_fixed_ci95": rci,
                    "D_mean": dm, "D_ci95": dci, "D_per_seed": " ".join(f"{x:.1f}" for x in d),
                    "unconstrained_gap": gap_unc, "D_over_gap": dm / gap_unc,
                    "unconstrained_PPO_mean": mp.mean(), "unconstrained_RPO_mean": mr.mean()})
summ = pd.DataFrame(summary)
summ.to_csv(out / "necessity_summary.csv", index=False)
pd.set_option("display.width", 220)
print(summ.round(2).to_string(index=False))

# pre-registered decision (primary metric = deterministic eval); thresholds rounded to 1 decimal
MIDPOINT, H3_THR = -578.4, 437.3
s0 = summ[summ.metric == "eval_det"].iloc[0]
print(f"\nInformativeness check: PPO at fixed sigma = {s0.PPO_fixed_mean:.1f}; threshold {MIDPOINT} -> "
      + ("informative (PPO fails at this sigma)" if s0.PPO_fixed_mean < MIDPOINT
         else "NOT informative (PPO already does well at this sigma)"))
for _, s in summ[summ.metric == "eval_det"].iterrows():
    role = "H3 (primary)" if s.rpo_alpha < 0.5 else "secondary (paper's alpha)"
    verdict = "below threshold" if s.D_mean < H3_THR else "at or above threshold"
    if abs(s.D_mean - H3_THR) <= s.D_ci95:
        verdict += " -> INCONCLUSIVE (95% CI includes the threshold)"
    print(f"{s.rpo_group} [{role}]: D = {s.D_mean:.1f} +/- {s.D_ci95:.1f} (n = {s.n_pairs}); threshold {H3_THR} -> "
          + verdict + f"; D excludes 0: {abs(s.D_mean) > s.D_ci95}")
    if s.n_pairs < 5:
        print(f"WARNING: only {s.n_pairs} complete seed pairs for {s.rpo_group}; report the missing run(s).")

# figure: training curves at fixed sigma, with the unconstrained runs for reference
fig, ax = plt.subplots(figsize=(3.5, 2.6))
ret = df[df.tag == "charts/episodic_return"]
start = ret.groupby(["algo", "seed"]).step.min().max()
grid = np.linspace(start, ret.step.max(), 200)
sig = nec.sigma_fixed.iloc[0]
curves = [(ppo_exp, f"PPO, σ fixed {sig:.2f}", "C0")] + [
    (e, f"RPO (α = {alpha_of[e]:g}), σ fixed {sig:.2f}", c) for e, c in zip(rpo_exps, ["C1", "C3"])]
for exp, lab, col in curves:
    Y = []
    for _, sdf in ret[ret.algo == exp].groupby("seed"):
        sdf = sdf.sort_values("step")
        Y.append(np.interp(grid, sdf.step, sdf.value.rolling(10, min_periods=1).mean()))
    Y = np.array(Y); m = Y.mean(0)
    ci = T95.get(len(Y) - 1, np.nan) * Y.std(0, ddof=1) / np.sqrt(len(Y))
    ax.plot(grid / 1e6, m, color=col, label=f"{lab} (n={len(Y)})")
    ax.fill_between(grid / 1e6, m - ci, m + ci, color=col, alpha=0.2)
ax.set_xlabel("Environment steps (millions)")
ax.set_ylabel("Training episodic return")
ax.legend(fontsize=6)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(out / "fixed_sigma_curves.pdf")
plt.close(fig)
print(f"\nwritten to {out}/")
