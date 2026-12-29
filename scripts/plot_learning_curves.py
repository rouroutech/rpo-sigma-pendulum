"""Fig. 3: training return for the floor and fixed-sigma conditions.

Lines: mean over five training seeds of the 10-episode rolling mean return.
Bands: 95% Student's t confidence interval over the five seeds.
Uses logged data only; no training.

Usage: python scripts/plot_learning_curves.py --out paper_figures/fig3.pdf
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--mech", default="results/scalars_mech.csv")
p.add_argument("--nec", default="results/scalars_nec.csv")
p.add_argument("--out", default="paper_figures/fig3.pdf")
p.add_argument("--smooth", type=int, default=10)
args = p.parse_args()

T95_DF4 = 2.776  # five seeds
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42, "axes.unicode_minus": True})

# experiment, label, colour (Okabe-Ito), line style
REF = [("mech_ppo", "PPO", "#555555", "--"),
       ("mech_rpo", r"RPO ($\alpha=0.5$)", "#E69F00", "--")]
FLOOR = REF + [("mech_floor025", r"PPO, $\sigma_{\min}=0.35$", "#56B4E9", "-"),
               ("mech_floor050", r"PPO, $\sigma_{\min}=0.71$", "#009E73", "-"),
               ("mech_floor100", r"PPO, $\sigma_{\min}=1.42$", "#0072B2", "-")]
FIXED = REF + [("nec_ppo_fix010", r"PPO, $\sigma=0.10$", "#0072B2", "-"),
               ("nec_rpo_a0050_fix010", r"RPO ($\alpha=0.05$), $\sigma=0.10$", "#009E73", "-"),
               ("nec_rpo_fix010", r"RPO ($\alpha=0.5$), $\sigma=0.10$", "#D55E00", "-")]

df = pd.concat([pd.read_csv(args.mech), pd.read_csv(args.nec)])
df = df[df.tag == "charts/episodic_return"]
grid = np.linspace(df.groupby(["algo", "seed"]).step.min().max(), df.step.max(), 200)

fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.1), sharey=True)
for ax, groups, title in [(axes[0], FLOOR, "(a) Standard-deviation floor"),
                          (axes[1], FIXED, r"(b) Fixed $\sigma=0.10$")]:
    for exp, label, colour, style in groups:
        d = df[df.algo == exp]
        Y = np.array([np.interp(grid, s.step, s.value.rolling(args.smooth, min_periods=1).mean())
                      for _, s in d.sort_values("step").groupby("seed")])
        assert len(Y) == 5, f"{exp}: expected 5 seeds, found {len(Y)}"
        m, ci = Y.mean(0), T95_DF4 * Y.std(0, ddof=1) / np.sqrt(5)
        ax.plot(grid / 1e6, m, color=colour, ls=style, lw=1.2, label=label)
        ax.fill_between(grid / 1e6, m - ci, m + ci, color=colour, alpha=0.15, lw=0)
    ax.set_title(title, fontsize=8)
    ax.set_xlabel("Environment steps (millions)")
    ax.set_xlim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, frameon=False)
axes[0].set_ylabel("Training episodic return")
fig.tight_layout()
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
fig.savefig(args.out, bbox_inches="tight")
print("wrote", args.out)
