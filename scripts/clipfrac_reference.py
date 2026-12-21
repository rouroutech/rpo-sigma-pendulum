"""Reference clipfrac values used by the update-health rule in PREREG_ADDENDUM.md.

The rule compares each necessity-check RPO group with unconstrained RPO from the sigma-floor
study. This script recomputes the two reference values from the logged runs, using the
pre-registered definition: mean clipfrac over all updates of each run, then the mean over seeds.
Expected (as written in PREREG_ADDENDUM.md): mech_rpo 0.300, mech_ppo 0.101.

Usage:  python scripts/clipfrac_reference.py --csv results/scalars_mech.csv
"""
import argparse

import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--csv", default="results/scalars_mech.csv")
p.add_argument("--groups", nargs="+", default=["mech_ppo", "mech_rpo"])
p.add_argument("--out", default="results/clipfrac_reference.csv")
args = p.parse_args()

df = pd.read_csv(args.csv)
d = df[(df.tag == "losses/clipfrac") & (df.algo.isin(args.groups))]
per_run = d.groupby(["algo", "seed"]).agg(mean_clipfrac=("value", "mean"), n_updates=("value", "size")).reset_index()
print(per_run.to_string(index=False))
if (per_run.n_updates != 488).any():
    print("WARNING: some runs do not have 488 updates; check the export.")
per_group = per_run.groupby("algo").agg(mean_clipfrac=("mean_clipfrac", "mean"), n_seeds=("seed", "nunique")).reset_index()
print("\nmean over seeds of the per-run mean:")
for r in per_group.itertuples():
    print(f"  {r.algo}: {r.mean_clipfrac:.3f} (n = {r.n_seeds})")
rpo = per_group.set_index("algo").mean_clipfrac.get("mech_rpo")
if rpo is not None:
    print(f"update-health threshold = 2 x mech_rpo = {2 * rpo:.3f} (PREREG_ADDENDUM.md uses 0.60)")
per_run.to_csv(args.out, index=False)
print(f"wrote {args.out}")
