"""Check that the mechanism script reproduces the original CleanRL scripts exactly.

Compares the logged training episodic returns of two runs with the same seed, e.g.
  original  runs/Pendulum-v1__ppo_1m__1__...   vs  mech  runs/Pendulum-v1__mech_ppo__1__...
Usage:  python check_equivalence.py RUN_DIR_A RUN_DIR_B
"""
import sys

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def returns(d):
    ea = EventAccumulator(d, size_guidance={"scalars": 0})
    ea.Reload()
    ev = ea.Scalars("charts/episodic_return")
    return np.array([e.step for e in ev]), np.array([e.value for e in ev])


(sa, va), (sb, vb) = returns(sys.argv[1]), returns(sys.argv[2])
n = min(len(va), len(vb))
same_steps = np.array_equal(sa[:n], sb[:n])
max_diff = float(np.max(np.abs(va[:n] - vb[:n]))) if n else float("nan")
print(f"episodes: {len(va)} vs {len(vb)}; same steps: {same_steps}; max |difference|: {max_diff:.6g}")
if len(va) == len(vb) and same_steps and max_diff == 0.0:
    print("IDENTICAL: the mech script reproduces the original run exactly.")
else:
    first = int(np.argmax(np.abs(va[:n] - vb[:n]) > 0)) if n else 0
    print(f"NOT identical; first differing episode index: {first}. "
          "Small CPU nondeterminism is possible; report it rather than hide it.")
