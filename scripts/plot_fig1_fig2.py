"""Fig. 1 (scaled reproduction) and Fig. 2 (standard-deviation floor) of the paper.

Fig. 1: lines are means over five training seeds; bands are 95% Student's t
confidence intervals. Returns in (a) are smoothed per seed with a 10-episode
rolling mean; sigma in (b) is exp(H - 0.5 ln(2 pi e)) from the logged entropy H.
Fig. 2: small points are training seeds; large markers and error bars are means
and 95% t intervals; the band is the unconstrained RPO mean and its 95% t interval.
Uses logged data only; no training.

Usage: python scripts/plot_fig1_fig2.py --outdir paper_figures
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--csv", default="results/scalars.csv")
p.add_argument("--per-seed", default="figures_mech/per_seed.csv")
p.add_argument("--outdir", default="paper_figures")
p.add_argument("--smooth", type=int, default=10)
args = p.parse_args()
out = Path(args.outdir)
out.mkdir(parents=True, exist_ok=True)

T95_DF4 = 2.776  # five seeds
PPO, RPO, FLOOR = "#555555", "#E69F00", "#0072B2"  # same colours as Fig. 3
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42})


def mean_ci(y):
    assert len(y) == 5, f"expected 5 seeds, found {len(y)}"
    return y.mean(0), T95_DF4 * y.std(0, ddof=1) / np.sqrt(5)


# ---------- Fig. 1 ----------
df = pd.read_csv(args.csv)
fig, axes = plt.subplots(2, 1, figsize=(3.5, 4.2), sharex=True)
for ax, tag in zip(axes, ["charts/episodic_return", "losses/entropy"]):
    d = df[df.tag == tag].sort_values("step")
    grid = np.linspace(d.groupby(["algo", "seed"]).step.min().max(), d.step.max(), 200)
    for exp, label, colour, style in [("ppo_1m", "PPO", PPO, "--"),
                                      ("rpo_1m", r"RPO ($\alpha=0.5$)", RPO, "-")]:
        Y = []
        for _, s in d[d.algo == exp].groupby("seed"):
            if tag == "losses/entropy":
                y = np.exp(s.value - 0.5 * np.log(2 * np.pi * np.e))
            else:
                y = s.value.rolling(args.smooth, min_periods=1).mean()
            Y.append(np.interp(grid, s.step, y))
        m, ci = mean_ci(np.array(Y))
        ax.plot(grid / 1e6, m, color=colour, ls=style, lw=1.3, label=label)
        ax.fill_between(grid / 1e6, m - ci, m + ci, color=colour, alpha=0.2, lw=0)
    ax.grid(alpha=0.3)
axes[0].set_ylabel("Training episodic return")
axes[0].set_title("(a)", loc="left", fontsize=8)
axes[0].legend(fontsize=8, loc="lower right", bbox_to_anchor=(1.02, 0.97), ncol=2, frameon=False)
axes[1].set_yscale("log")
axes[1].set_yticks([0.02, 0.05, 0.1, 0.2, 0.5, 1, 2])
axes[1].get_yaxis().set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
axes[1].minorticks_off()
axes[1].set_ylabel(r"Action standard deviation $\sigma$")
axes[1].set_title("(b)", loc="left", fontsize=8)
axes[1].set_xlabel("Environment steps (millions)")
axes[1].set_xlim(0, 1)
fig.tight_layout()
fig.savefig(out / "fig1.pdf", bbox_inches="tight")
plt.close(fig)

# ---------- Fig. 2 ----------
ps = pd.read_csv(args.per_seed)
x = np.array([0.0, 0.35, 0.71, 1.42])
groups = [ps[ps.exp == e].sort_values("seed").eval_det.to_numpy()
          for e in ["mech_ppo", "mech_floor025", "mech_floor050", "mech_floor100"]]
stats = [mean_ci(g) for g in groups]
m, ci = np.array([s[0] for s in stats]), np.array([s[1] for s in stats])
rm, rci = mean_ci(ps[ps.exp == "mech_rpo"].eval_det.to_numpy())

fig, ax = plt.subplots(figsize=(3.5, 2.7))
ax.axhspan(rm - rci, rm + rci, color=RPO, alpha=0.2, lw=0)
ax.axhline(rm, color=RPO, lw=1.3, label=r"Unconstrained RPO ($\alpha=0.5$)")
ax.errorbar(x, m, yerr=ci, color=FLOOR, marker="o", ms=5, lw=1.3, capsize=3, label="PPO")
for xi, g in zip(x, groups):  # seeds drawn beside the mean so that neither hides the other
    ax.scatter(xi + 0.05 + np.linspace(0, 0.04, 5), g, s=11, color=FLOOR, alpha=0.75,
               edgecolors="white", linewidths=0.3, zorder=3,
               label="PPO, single training seeds" if xi == 0 else None)
ax.set_xticks(x)
ax.set_xticklabels(["none", "0.35", "0.71", "1.42"])
ax.set_xlabel(r"Standard-deviation floor $\sigma_{\min}$")
ax.set_ylabel("Deterministic evaluation return")
ax.grid(alpha=0.3)
ax.legend(fontsize=8, loc="lower right")
fig.tight_layout()
fig.savefig(out / "fig2.pdf", bbox_inches="tight")
print("wrote", out / "fig1.pdf", "and", out / "fig2.pdf")
