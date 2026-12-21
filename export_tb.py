"""Export CleanRL TensorBoard logs to one long CSV (raw results for results/raw/).

CleanRL names each run  runs/{env_id}__{exp_name}__{seed}__{timestamp}.
Usage:  python export_tb.py --runs runs --include _1m --out results/scalars.csv
"""
import argparse
import csv
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

TAGS = ["charts/episodic_return", "losses/entropy", "losses/approx_kl",
        "losses/clipfrac", "charts/SPS",
        "charts/sigma_raw", "charts/sigma_effective"]  # sigma tags exist only in mech runs

p = argparse.ArgumentParser()
p.add_argument("--runs", default="runs")
p.add_argument("--out", default="results/scalars.csv")
p.add_argument("--include", default="_1m",
               help="only export runs whose exp_name contains this (skips short test runs)")
args = p.parse_args()

rows = 0
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
with open(args.out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["run", "env_id", "algo", "seed", "tag", "step", "value"])
    for run_dir in sorted(Path(args.runs).iterdir()):
        if not run_dir.is_dir():
            continue
        parts = run_dir.name.split("__")
        if len(parts) < 4:
            print(f"skip (unexpected name): {run_dir.name}")
            continue
        env_id, algo, seed = parts[0], parts[1], int(parts[2])
        if args.include not in algo:
            print(f"skip (not {args.include}): {run_dir.name}")
            continue
        ea = EventAccumulator(str(run_dir), size_guidance={"scalars": 0})
        ea.Reload()
        available = set(ea.Tags()["scalars"])
        for tag in TAGS:
            if tag not in available:
                continue
            for ev in ea.Scalars(tag):
                w.writerow([run_dir.name, env_id, algo, seed, tag, ev.step, ev.value])
                rows += 1
        print(f"{run_dir.name}: {sorted(available & set(TAGS))}")
print(f"wrote {rows} rows to {args.out}")
