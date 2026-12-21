"""Analysis for the sigma-floor mechanism study.

Inputs : runs/*mech_*/eval_summary.json (final evaluation) and the exported scalars CSV.
Outputs: per-seed and per-group tables, gap-closure ratio G with bootstrap CIs, figures.

  G = (R_floor - R_PPO) / (R_RPO - R_PPO)
  G = 0: the floor recovers none of RPO's advantage; G = 1: all of it.

Usage: python analyse_mech.py --runs runs --csv results/scalars_mech.csv --outdir figures_mech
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
ORDER = ["mech_ppo", "mech_rpo", "mech_floor025", "mech_floor050", "mech_floor100"]

p = argparse.ArgumentParser()
p.add_argument("--runs", default="runs")
p.add_argument("--csv", default="results/scalars_mech.csv")
p.add_argument("--outdir", default="figures_mech")
p.add_argument("--final-frac", type=float, default=0.1)
p.add_argument("--n-boot", type=int, default=10000)
p.add_argument("--boot-seed", type=int, default=0)
p.add_argument("--exclude-seeds", type=int, nargs="*", default=[],
               help="optional: leave out seeds, e.g. for a sensitivity check")
args = p.parse_args()
out = Path(args.outdir); out.mkdir(parents=True, exist_ok=True)


def label(exp, sig=None):
    names = {"mech_ppo": "PPO", "mech_rpo": "RPO (α = 0.5)"}
    if exp in names:
        return names[exp]
    return f"PPO + σ_min = {sig:.2f}" if sig is not None else exp


# ---------- per-seed table ----------
summ = []
for f in sorted(Path(args.runs).glob("*mech_*/eval_summary.json")):
    j = json.loads(f.read_text())
    summ.append({"exp": j["exp_name"], "seed": j["seed"], "sigma_min": j["sigma_min"],
                 "rpo_alpha": j["rpo_alpha"], "final_step": j["final_global_step"],
                 "eval_det": j["eval_deterministic_mean"], "eval_sto": j["eval_stochastic_mean"],
                 "sigma_eff_final": j["final_sigma_effective"], "sigma_raw_final": j["final_sigma_raw"]})
summ = pd.DataFrame(summ)
summ = summ[~summ.seed.isin(args.exclude_seeds)]
if summ.empty:
    raise SystemExit("no eval_summary.json found under runs/*mech_*")

df = pd.read_csv(args.csv)
df = df[~df.seed.isin(args.exclude_seeds)]
ret = df[df.tag == "charts/episodic_return"]
train = []
for (exp, seed), g in ret.groupby(["algo", "seed"]):
    cut = g.step.max() * (1 - args.final_frac)
    train.append({"exp": exp, "seed": seed, "train_final": g[g.step >= cut].value.mean()})
per_seed = summ.merge(pd.DataFrame(train), on=["exp", "seed"], how="left")

# floor binding: fraction of updates in which the floor was active (sigma_raw below sigma_min)
sr = df[df.tag == "charts/sigma_raw"].rename(columns={"algo": "exp"})
bind = []
for (exp, seed), g in sr.groupby(["exp", "seed"]):
    smin = summ.loc[(summ.exp == exp) & (summ.seed == seed), "sigma_min"]
    smin = float(smin.iloc[0]) if len(smin) else 0.0
    bind.append({"exp": exp, "seed": seed,
                 "floor_active_frac": float((g.value < smin).mean()) if smin > 0 else np.nan})
if bind:
    per_seed = per_seed.merge(pd.DataFrame(bind), on=["exp", "seed"], how="left")
per_seed = per_seed.sort_values(["exp", "seed"])
per_seed.to_csv(out / "per_seed.csv", index=False)

# budget check
if per_seed.final_step.nunique() > 1:
    print("WARNING: runs ended at different steps:", sorted(per_seed.final_step.unique()))

# ---------- group table ----------
metrics = ["train_final", "eval_det", "eval_sto", "sigma_eff_final"]
rows = []
for exp, g in per_seed.groupby("exp"):
    r = {"exp": exp, "label": label(exp, g.sigma_min.iloc[0] if g.sigma_min.iloc[0] > 0 else None),
         "n": len(g)}
    for m in metrics:
        v = g[m].dropna().to_numpy()
        r[f"{m}_mean"] = v.mean() if len(v) else np.nan
        r[f"{m}_ci95"] = T95.get(len(v) - 1, np.nan) * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan
    if "floor_active_frac" in g:
        r["floor_active_frac_mean"] = g.floor_active_frac.mean()
    rows.append(r)
groups = pd.DataFrame(rows).set_index("exp").reindex([e for e in ORDER if e in set(per_seed.exp)])
groups.to_csv(out / "group_summary.csv")
pd.set_option("display.width", 200)
print(groups.round(3).to_string())

# ---------- gap-closure ratio G with bootstrap over seeds ----------
rng = np.random.default_rng(args.boot_seed)


def vals(exp, m):
    return per_seed.loc[per_seed.exp == exp, m].dropna().to_numpy()


g_rows = []
for m in ["eval_det", "train_final"]:
    ppo, rpo = vals("mech_ppo", m), vals("mech_rpo", m)
    if len(ppo) < 2 or len(rpo) < 2:
        continue
    for exp in [e for e in ORDER[2:] if e in set(per_seed.exp)]:
        fl = vals(exp, m)
        point = (fl.mean() - ppo.mean()) / (rpo.mean() - ppo.mean())
        bs = []
        for _ in range(args.n_boot):
            a, b, c = (rng.choice(x, len(x)).mean() for x in (ppo, rpo, fl))
            if abs(b - a) > 1e-9:
                bs.append((c - a) / (b - a))
        lo, hi = np.percentile(bs, [2.5, 97.5])
        g_rows.append({"metric": m, "exp": exp, "G": point, "ci_low": lo, "ci_high": hi,
                       "rpo_minus_ppo": rpo.mean() - ppo.mean(), "n_boot_valid": len(bs)})
gdf = pd.DataFrame(g_rows)
gdf.to_csv(out / "gap_closure.csv", index=False)
print("\nGap-closure ratio G (bootstrap 95% CI over seeds):")
print(gdf.round(3).to_string(index=False))
if not gdf.empty and (gdf.rpo_minus_ppo.abs() < 50).any():
    print("NOTE: RPO-PPO gap is small for some metric; G is unstable there - report the raw returns too.")

# ---------- figures ----------
sig_of = per_seed.groupby("exp").sigma_min.first()


def curve_plot(tag, ylabel, fname, smooth):
    d = df[df.tag == tag]
    if d.empty:
        return
    start = d.groupby(["algo", "seed"]).step.min().max()
    grid = np.linspace(start, d.step.max(), 200)
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for exp in [e for e in ORDER if e in set(d.algo)]:
        Y = []
        for _, s in d[d.algo == exp].groupby("seed"):
            s = s.sort_values("step")
            Y.append(np.interp(grid, s.step, s.value.rolling(smooth, min_periods=1).mean()))
        Y = np.array(Y)
        m = Y.mean(0)
        ci = T95.get(len(Y) - 1, np.nan) * Y.std(0, ddof=1) / np.sqrt(len(Y)) if len(Y) > 1 else 0 * m
        smin = sig_of.get(exp, 0)
        ax.plot(grid / 1e6, m, label=label(exp, smin if smin > 0 else None) + f" (n={len(Y)})")
        ax.fill_between(grid / 1e6, m - ci, m + ci, alpha=0.2)
    ax.set_xlabel("Environment steps (millions)")
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=6)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / fname)
    plt.close(fig)


curve_plot("charts/episodic_return", "Training episodic return", "return_curves.pdf", 10)
curve_plot("charts/sigma_effective", "Effective action std σ", "sigma_curves.pdf", 1)

# per-seed deterministic evaluation, every seed shown
fig, ax = plt.subplots(figsize=(3.5, 2.6))
present = [e for e in ORDER if e in set(per_seed.exp)]
for i, exp in enumerate(present):
    v = vals(exp, "eval_det")
    ax.scatter(np.full(len(v), i) + np.linspace(-0.12, 0.12, len(v)), v, s=14, alpha=0.8)
    ax.errorbar(i + 0.3, v.mean(), yerr=groups.loc[exp, "eval_det_ci95"], fmt="k_", capsize=3)
ax.set_xticks(range(len(present)))
ax.set_xticklabels([label(e, sig_of.get(e) if sig_of.get(e, 0) > 0 else None).replace(" + ", "\n+ ")
                    for e in present], fontsize=6)
ax.set_ylabel("Deterministic eval return")
ax.grid(alpha=0.3, axis="y")
fig.tight_layout()
fig.savefig(out / "eval_det_per_seed.pdf")
plt.close(fig)
# dose-response: deterministic eval vs sigma_min (PPO plotted at sigma_min = 0, RPO as a band)
fig, ax = plt.subplots(figsize=(3.5, 2.6))
xs, ms, cis = [], [], []
for exp in ["mech_ppo"] + [e for e in ORDER[2:] if e in set(per_seed.exp)]:
    if exp not in groups.index:
        continue
    xs.append(0.0 if exp == "mech_ppo" else float(sig_of[exp]))
    ms.append(groups.loc[exp, "eval_det_mean"]); cis.append(groups.loc[exp, "eval_det_ci95"])
    v = vals(exp, "eval_det")
    ax.scatter(np.full(len(v), xs[-1]), v, s=10, alpha=0.5, color="C0")
ax.errorbar(xs, ms, yerr=cis, fmt="o-", color="C0", capsize=3, label="PPO (+ σ floor)")
if "mech_rpo" in groups.index:
    m, ci = groups.loc["mech_rpo", "eval_det_mean"], groups.loc["mech_rpo", "eval_det_ci95"]
    ax.axhline(m, color="C1", label="RPO (α = 0.5)")
    ax.axhspan(m - ci, m + ci, color="C1", alpha=0.2)
ax.set_xlabel("σ_min (0 = no floor)")
ax.set_ylabel("Deterministic eval return")
ax.legend(fontsize=6)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(out / "dose_response.pdf")
plt.close(fig)
print(f"\nfigures and tables written to {out}/")
