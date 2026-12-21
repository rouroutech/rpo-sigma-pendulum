# Submission prep: configs, checks and environment

From the CleanRL root, venv active (`source .venv/bin/activate`). No training runs are needed;
everything here reads existing runs and logs and takes a few minutes.
Do not edit results/provenance.txt, PREREGISTRATION.md or PREREG_ADDENDUM.md.
Do steps 0-5, then **stop and report to the user**.

## 0. Files
| File | Where |
|---|---|
| `configs/*.json` (10 files) | `configs/` (next to the existing `sigma_min.json`; do not overwrite it) |
| `scripts/*.py` (4 files) | new folder `scripts/` |
| `hyperparameters.md`, `AI_acknowledgement_draft.md`, `HOWTO_submission.md` | repo root |
| `preview/paired_floor.csv` | not needed; reference values for step 4 |

## 1. Configs reproduce the original commands (no training)
```
for c in configs/{ppo_1m,rpo_1m}.json configs/mech_*.json configs/nec_*.json; do
  python scripts/run_from_config.py "$c" --seeds 1 --dry-run
done
```
Each config prints one command. A sha256 mismatch stops with an error: report it, do not change
the config or the script. Also compare each printed command with the matching line in
run_manifest*.csv / provenance.txt: only flags that are CleanRL defaults should be extra.

## 2. clipfrac reference values
```
python scripts/clipfrac_reference.py --csv results/scalars_mech.csv --out results/clipfrac_reference.csv
```
PREREG_ADDENDUM.md states mech_rpo 0.300 and mech_ppo 0.101. Report whether they match (3 d.p.).

## 3. Full-tag equivalence check (the smoke runs from 2026-12-06)
```
python scripts/compare_runs_all_tags.py runs_smoke/Pendulum-v1__eq_ppo_orig__1__1796577165 runs_smoke/Pendulum-v1__eq_ppo_mech__1__1796577172
python scripts/compare_runs_all_tags.py runs_smoke/Pendulum-v1__eq_rpo_orig__1__1796577180 runs_smoke/Pendulum-v1__eq_rpo_mech__1__1796577187
```
Expected: "IDENTICAL on every compared tag" for both. Save both outputs to
`results/equivalence_all_tags.txt`.

## 4. Paired analysis (post hoc, not pre-registered)
```
python scripts/paired_analysis.py --per-seed figures_mech/per_seed.csv --out results/paired_floor.csv
```
Should match preview/paired_floor.csv (e.g. eval_det, mech_floor050 - mech_rpo: -5.4 +/- 6.6).

## 5. Software environment and hardware
```
python -m pip freeze > requirements.txt
python --version; sw_vers; uname -m; sysctl -n machdep.cpu.brand_string; sysctl -n hw.memsize
```

## Report to the user
The full console output of steps 1-5 (step 1 can be summarised as "10 commands printed, no
mismatch" if that is the case), plus the files results/clipfrac_reference.csv,
results/equivalence_all_tags.txt, results/paired_floor.csv and requirements.txt.

## 6. After the user's go-ahead: record the checks (append only)
1. Append the whole of `provenance_append_2026-12-21.txt` to the end of `results/provenance.txt`
   (`cat provenance_append_2026-12-21.txt >> results/provenance.txt`). Change no earlier line.
2. In `requirements.txt`, replace the line `cleanrl @ file:///...` with these two comment lines:
   ```
   # cleanrl 2.0.0b1 is not installed from PyPI: the training scripts run from the CleanRL source
   # (commit fe8d8a03c41a7ef5b523e2e354bd01c363e786bb) included in this repository; see README.md.
   ```
   Leave every other line as frozen.
3. Show the user `tail -40 results/provenance.txt` and `git diff`-style before/after of requirements.txt, then stop.
