"""Post-hoc paired comparison of the sigma-floor groups with RPO and with PPO (not pre-registered).

For each floor group F and each seed s: D_s = R_F(s) - R_ref(s), where ref is mech_rpo or mech_ppo.
Pairing by seed is valid because the same seed gives the same network initialisation and the same
evaluation states in every group. Reports the mean of D with a 95% t-interval over the seeds.
Label these results as post hoc in the paper: PREREGISTRATION.md does not include them.

Input: the per-seed table written by analyse_mech.py.
Usage:  python scripts/paired_analysis.py --per-seed figures_mech/per_seed.csv --out results/paired_floor.csv
"""
import argparse

import numpy as np
import pandas as pd

T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}  # same table as analyse_mech.py

p = argparse.ArgumentParser()
p.add_argument("--per-seed", default="figures_mech/per_seed.csv")
p.add_argument("--out", default="results/paired_floor.csv")
p.add_argument("--metrics", nargs="+", default=["eval_det", "train_final"])
args = p.parse_args()

ps = pd.read_csv(args.per_seed)
floors = sorted(e for e in ps.exp.unique() if e.startswith("mech_floor"))
rows = []
for metric in args.metrics:
    wide = ps.pivot(index="seed", columns="exp", values=metric)
    for ref in ["mech_rpo", "mech_ppo"]:
        for f in floors:
            pair = wide[[f, ref]].dropna()
            d = (pair[f] - pair[ref]).to_numpy()
            n = len(d)
            half = T95[n - 1] * d.std(ddof=1) / np.sqrt(n) if n > 1 else float("nan")
            rows.append({"metric": metric, "group": f, "reference": ref, "n_pairs": n,
                         "D_mean": d.mean(), "D_ci95": half, "ci_low": d.mean() - half, "ci_high": d.mean() + half,
                         "D_per_seed": " ".join(f"{v:.1f}" for v in d)})
out = pd.DataFrame(rows)
for r in out.itertuples():
    print(f"[{r.metric}] {r.group} - {r.reference}: D = {r.D_mean:.1f} ± {r.D_ci95:.1f} "
          f"(95% t-CI [{r.ci_low:.1f}, {r.ci_high:.1f}], n = {r.n_pairs}); per seed: {r.D_per_seed}")
out.to_csv(args.out, index=False)
print(f"wrote {args.out}")
