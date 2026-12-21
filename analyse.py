"""Learning curves (mean +/- 95% CI over seeds) and a final-performance table.

Usage:  python analyse.py --csv results/scalars.csv --outdir figures
Outputs: figures/return_curve.pdf, figures/entropy_curve.pdf,
         figures/final_return.csv (per seed) and final_summary.csv
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# two-sided 95% t critical values, df = n-1
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447,
       7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 15: 2.131, 20: 2.086}
LABEL = {"ppo_1m": "PPO", "rpo_1m": "RPO (α = 0.5)",
         "ppo_continuous_action": "PPO", "rpo_continuous_action": "RPO (α = 0.5)"}


def t95(n):
    df = n - 1
    return T95.get(df, T95[max(k for k in T95 if k <= df)]) if df >= 1 else np.nan


def curves(df, tag, grid, smooth):
    """Per seed: rolling mean over `smooth` points, then interpolate onto the grid."""
    out = {}
    for algo, g in df[df.tag == tag].groupby("algo"):
        per_seed = []
        for _, s in g.groupby("seed"):
            s = s.sort_values("step")
            y = s.value.rolling(smooth, min_periods=1).mean().to_numpy()
            per_seed.append(np.interp(grid, s.step.to_numpy(), y,
                                      left=np.nan, right=np.nan))
        out[algo] = np.array(per_seed)
    return out


def plot(curv, grid, ylabel, path):
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for algo, Y in curv.items():
        n = np.sum(~np.isnan(Y), axis=0)
        m = np.nanmean(Y, axis=0)
        se = np.nanstd(Y, axis=0, ddof=1) / np.sqrt(n)
        ci = se * np.array([t95(k) for k in n])
        ax.plot(grid / 1e6, m, label=f"{LABEL.get(algo, algo)} (n={Y.shape[0]})")
        ax.fill_between(grid / 1e6, m - ci, m + ci, alpha=0.25)
    ax.set_xlabel("Environment steps (millions)")
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


p = argparse.ArgumentParser()
p.add_argument("--csv", default="results/scalars.csv")
p.add_argument("--outdir", default="figures")
p.add_argument("--final-frac", type=float, default=0.1,
               help="final performance = mean episodic return over the last fraction of training")
p.add_argument("--smooth", type=int, default=10)
args = p.parse_args()

df = pd.read_csv(args.csv)
out = Path(args.outdir); out.mkdir(parents=True, exist_ok=True)
def grid_for(tag):
    d = df[df.tag == tag]
    start = d.groupby(["algo", "seed"]).step.min().max()  # first step every run has
    return np.linspace(start, d.step.max(), 200)


g = grid_for("charts/episodic_return")
plot(curves(df, "charts/episodic_return", g, args.smooth), g,
     "Episodic return", out / "return_curve.pdf")
if (df.tag == "losses/entropy").any():
    g = grid_for("losses/entropy")
    plot(curves(df, "losses/entropy", g, 1), g,
         "Policy entropy (nats)", out / "entropy_curve.pdf")

# final performance per seed
ret = df[df.tag == "charts/episodic_return"]
per_seed = []
for (algo, seed), g in ret.groupby(["algo", "seed"]):
    cut = g.step.max() * (1 - args.final_frac)
    per_seed.append({"algo": algo, "seed": seed,
                     "final_return": g[g.step >= cut].value.mean(),
                     "last_step": g.step.max(), "n_episodes": len(g)})
per_seed = pd.DataFrame(per_seed)
per_seed.to_csv(out / "final_return.csv", index=False)

summ = per_seed.groupby("algo").final_return.agg(["count", "mean", "std"])
summ["ci95"] = [t95(n) * s / np.sqrt(n) for n, s in zip(summ["count"], summ["std"])]
summ.to_csv(out / "final_summary.csv")
print(per_seed.to_string(index=False))
print()
print(summ.round(1).to_string())

# check for an unequal budget, the most common silent confound
steps = per_seed.groupby("algo").last_step.agg(["min", "max"])
if steps["min"].nunique() > 1 or (steps["min"] != steps["max"]).any():
    print("\nWARNING: runs reached different final steps - budgets may not match:")
    print(steps)
