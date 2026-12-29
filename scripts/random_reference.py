"""Post hoc reference: return of a uniform random policy on Pendulum-v1.

Uses the same 100 evaluation reset seeds as the trained policies
(10000 + 100 * seed + i, seeds 1-5, 20 episodes each). No training.
Usage: python scripts/random_reference.py --out results/random_reference.csv
"""
import argparse
import csv

import gymnasium as gym
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--out", default="results/random_reference.csv")
args = p.parse_args()

env = gym.make("Pendulum-v1")
rows = []
for seed in range(1, 6):
    env.action_space.seed(seed)
    for i in range(20):
        reset_seed = 10000 + 100 * seed + i
        env.reset(seed=reset_seed)
        total, done = 0.0, False
        while not done:
            _, r, term, trunc, _ = env.step(env.action_space.sample())
            total += float(r)
            done = term or trunc
        rows.append((seed, reset_seed, total))
env.close()

with open(args.out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["seed", "reset_seed", "episodic_return"])
    w.writerows(rows)

m = np.array([np.mean([r[2] for r in rows if r[0] == s]) for s in range(1, 6)])
ci = 2.776 * m.std(ddof=1) / np.sqrt(5)
print("per-seed means:", np.round(m, 1))
print(f"random policy: {m.mean():.1f} +/- {ci:.1f} (95% t CI over 5 seeds, 100 episodes)")
