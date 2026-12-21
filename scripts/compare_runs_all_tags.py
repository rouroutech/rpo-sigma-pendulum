"""Compare two runs on every logged scalar, not only the training returns.

check_equivalence.py compares the training episodic returns. This script extends the check to
all scalar tags the two runs share (entropy, approx_kl, clipfrac, value loss, policy loss, ...),
and to eval_summary.json when both runs have one. Timing tags (charts/SPS) and the learning
rate are skipped: SPS depends on wall-clock time, and the learning rate is a fixed schedule.

Usage:  python scripts/compare_runs_all_tags.py RUN_DIR_A RUN_DIR_B
Example (validity check in PREREGISTRATION.md, 8,192 steps, seed 1):
  python scripts/compare_runs_all_tags.py runs_smoke/Pendulum-v1__eq_ppo_orig__1__1796577165 \
                                          runs_smoke/Pendulum-v1__eq_ppo_mech__1__1796577172
"""
import json
import sys
from pathlib import Path

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

SKIP = {"charts/SPS"}


def load(d):
    ea = EventAccumulator(str(d), size_guidance={"scalars": 0})
    ea.Reload()
    return {t: ea.Scalars(t) for t in ea.Tags()["scalars"]}


a_dir, b_dir = Path(sys.argv[1]), Path(sys.argv[2])
A, B = load(a_dir), load(b_dir)
common = sorted((set(A) & set(B)) - SKIP)
only = sorted((set(A) ^ set(B)) - SKIP)
all_ok = True
print(f"A: {a_dir.name}\nB: {b_dir.name}\n")
for tag in common:
    sa = np.array([e.step for e in A[tag]]); va = np.array([e.value for e in A[tag]])
    sb = np.array([e.step for e in B[tag]]); vb = np.array([e.value for e in B[tag]])
    same = len(va) == len(vb) and np.array_equal(sa, sb) and np.array_equal(va, vb)
    diff = float(np.max(np.abs(va[:min(len(va), len(vb))] - vb[:min(len(va), len(vb))]))) if len(va) and len(vb) else float("nan")
    all_ok &= same
    print(f"{tag:32s} {len(va):5d} vs {len(vb):5d} points  max |diff| {diff:.6g}  {'IDENTICAL' if same else 'DIFFERENT'}")
if only:
    print(f"\ntags in only one run (not compared): {', '.join(only)}")

ja, jb = a_dir / "eval_summary.json", b_dir / "eval_summary.json"
if ja.exists() and jb.exists():
    x, y = json.loads(ja.read_text()), json.loads(jb.read_text())
    print()
    for k in ["eval_deterministic_returns", "eval_stochastic_returns", "eval_seeds",
              "final_global_step", "final_sigma_raw", "final_sigma_effective"]:
        same = x.get(k) == y.get(k)
        all_ok &= same
        print(f"eval_summary.json {k:28s} {'IDENTICAL' if same else 'DIFFERENT'}")
else:
    print("\neval_summary.json: not in both runs (the original CleanRL scripts do not write one); skipped")

print("\nRESULT:", "IDENTICAL on every compared tag" if all_ok else "NOT identical; see the lines marked DIFFERENT")
