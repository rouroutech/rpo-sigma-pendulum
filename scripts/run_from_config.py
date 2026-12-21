"""Launch the runs of one experiment from its configuration file.

Each file in configs/ records every argument of one experiment (CleanRL defaults included),
the training script and its sha256, and the seeds. This script checks the sha256, builds the
command line and runs one process per seed. Passing every argument explicitly gives the same
values as the original runs, which set only the non-default ones on the command line.

Run from the CleanRL root with the venv active:
  python scripts/run_from_config.py configs/mech_floor050.json            # all seeds
  python scripts/run_from_config.py configs/mech_floor050.json --seeds 1  # one seed
  python scripts/run_from_config.py configs/mech_floor050.json --dry-run  # print commands only
"""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("config")
p.add_argument("--seeds", type=int, nargs="*", default=None, help="default: the seeds in the config")
p.add_argument("--dry-run", action="store_true")
args = p.parse_args()

cfg = json.loads(Path(args.config).read_text())
script = Path(cfg["script"])
sha = hashlib.sha256(script.read_bytes()).hexdigest()
if sha != cfg["script_sha256"]:
    sys.exit(f"{script}: sha256 {sha} does not match the config ({cfg['script_sha256']}); "
             "this is not the script that produced the reported runs.")


def flags(a):
    out = []
    for k, v in a.items():
        name = "--" + k.replace("_", "-")
        if v is None:
            continue  # tyro default None (e.g. target_kl): nothing to pass
        if isinstance(v, bool):
            out.append(name if v else "--no-" + k.replace("_", "-"))
        else:
            out += [name, str(v)]
    return out


for seed in (args.seeds or cfg["seeds"]):
    cmd = [sys.executable, str(script), *flags(cfg["args"]), "--seed", str(seed)]
    print(" ".join(cmd), flush=True)
    if not args.dry_run:
        subprocess.run(cmd, check=True)
