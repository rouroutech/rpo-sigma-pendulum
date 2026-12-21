"""Pick the sigma_min levels from the finished PPO/RPO runs, BEFORE any floor run is trained.

For a Gaussian policy the entropy per action dimension depends only on sigma:
    H = 0.5 * ln(2*pi*e*sigma^2)   =>   sigma = exp(H - 0.5*ln(2*pi*e))
RPO only shifts the mean, so the same relation holds for RPO's logged entropy.

Usage:  python choose_sigma_min.py --csv results/scalars.csv --out configs/sigma_min.json
"""
import argparse
import json
import math
from pathlib import Path

import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--csv", default="results/scalars.csv")
p.add_argument("--rpo-exp", default="rpo_1m")
p.add_argument("--ppo-exp", default="ppo_1m")
p.add_argument("--seeds", type=int, nargs="*", default=None, help="default: all seeds in the CSV")
p.add_argument("--action-dim", type=int, default=1, help="Pendulum-v1 has 1")
p.add_argument("--last-n", type=int, default=20, help="average entropy over each run's last N updates")
p.add_argument("--levels", type=float, nargs="+", default=[0.25, 0.5, 1.0],
               help="sigma_min as multiples of RPO's late-training sigma")
p.add_argument("--out", default="configs/sigma_min.json")
args = p.parse_args()

df = pd.read_csv(args.csv)
C = 0.5 * math.log(2 * math.pi * math.e)


def late_sigma(exp):
    d = df[(df.algo == exp) & (df.tag == "losses/entropy")]
    if args.seeds:
        d = d[d.seed.isin(args.seeds)]
    if d.empty:
        raise SystemExit(f"no entropy data for {exp}")
    per_seed = {}
    for seed, g in d.groupby("seed"):
        h = g.sort_values("step").value.tail(args.last_n).mean() / args.action_dim  # summed over action dims
        per_seed[int(seed)] = {"entropy": h, "sigma": math.exp(h - C)}
    sig = sum(v["sigma"] for v in per_seed.values()) / len(per_seed)  # mean of per-seed sigma
    return sig, per_seed


s_rpo, ps_rpo = late_sigma(args.rpo_exp)
s_ppo, ps_ppo = late_sigma(args.ppo_exp)
s_ref = round(s_rpo, 2)  # reference value written into the pre-registration
levels = {f"floor{int(round(k * 100)):03d}": round(k * s_ref, 2) for k in args.levels}

out = {
    "method": f"mean over seeds of exp(H - 0.5 ln(2 pi e)), H = mean entropy of each run's last {args.last_n} updates",
    "rpo_sigma_ref": s_ref, "rpo_per_seed": ps_rpo,
    "ppo_late_sigma": s_ppo, "ppo_per_seed": ps_ppo,
    "sigma_min": levels,
}
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
Path(args.out).write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
for name, v in levels.items():
    if v <= s_ppo:
        print(f"NOTE: {name} = {v} is not above PPO's late sigma ({s_ppo:.3g}); "
              "that floor may never bind for PPO. Consider a higher level before training.")
