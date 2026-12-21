# Setting up the online repository

Goal: a new, clean repository that holds only this project's own files plus the two CleanRL scripts it
builds on, with the same relative paths as the CleanRL working folder, so every script, config and
provenance path still works. Source folder: `~/Desktop/cleanrl-master` (SRC). New folder:
`~/Desktop/rpo-sigma-pendulum` (DST). The user has created an EMPTY private GitHub repository
`rouroutech/rpo-sigma-pendulum` (no README, no licence, no .gitignore).

Do not move, edit or delete anything in SRC. Copy only. Do not put the paper, the project workbook,
.venv, wandb/ or videos/ in DST.
Do steps 1-4, then **stop and report to the user**. Step 5 only after the user's go-ahead.

## 1. Copy into DST (keep relative paths)
| What | From SRC | To DST |
|---|---|---|
| Original CleanRL scripts (unchanged) | `cleanrl/ppo_continuous_action.py`, `cleanrl/rpo_continuous_action.py` | `cleanrl/` |
| Own training scripts | `cleanrl/ppo_mech_continuous_action.py`, `cleanrl/ppo_nec_continuous_action.py` | `cleanrl/` |
| CleanRL licence | `LICENSE` | `cleanrl/LICENSE_CleanRL` |
| Run scripts | `run_pendulum.sh`, `run_mech.sh`, `run_necessity.sh` | root |
| Analysis and check scripts | `export_tb.py`, `analyse.py`, `analyse_mech.py`, `analyse_necessity.py`, `choose_sigma_min.py`, `check_equivalence.py` | root |
| Submission scripts | `scripts/` (4 files) | `scripts/` |
| Configs | `configs/` (sigma_min.json + 10 experiment configs) | `configs/` |
| Pre-registrations and HOWTOs | `PREREGISTRATION.md`, `PREREG_ADDENDUM.md`, `HOWTO_mech.md`, `HOWTO_nec.md`, `HOWTO_submission.md`, `HOWTO_repo.md` | root |
| Docs | `hyperparameters.md` | root |
| Records and derived results | `results/` (manifests, provenance.txt, scalars*.csv, logs, diffs, CSVs) | `results/` |
| Raw TensorBoard logs | `runs/` (all reported runs) and `runs_smoke/` (checks) | same |
| Figures and tables | `figures*/` folders written by the analysis scripts | same |
| Environment | `requirements.txt` | root |

Check: `shasum -a 256` of the four files in DST `cleanrl/` must match results/provenance.txt
(326dd867..., a6876a9b..., 24d730b1..., de83ae37...).
Leave out `AI_acknowledgement_draft.md` (it goes into README.md later). If a file listed above does not exist,
or SRC has other project files not listed (for example from 2026-12-04 to 12-06), list them in the report; do not guess.

## 2. .gitignore in DST
```
.venv/
__pycache__/
*.pyc
.DS_Store
wandb/
videos/
*.cleanrl_model
```
(Figure PDFs are kept: they are figures, not the paper. Keep the paper itself out of DST.)

## 3. Privacy and size check (report only, change nothing)
- `du -sh DST` and the 10 largest files (`find DST -type f -print0 | xargs -0 du -h | sort -rh | head`).
  Flag any file over 50 MB (GitHub warns at 50 MB, refuses at 100 MB).
- `grep -rIl -i -E "jessie|liu|/Users/" DST` (text files) and list each hit with one example line.
  Expected places: host names in run_manifest*.csv, paths in logs or provenance. Do not edit records
  (provenance and manifests are append-only); just report, and the user decides.
- Confirm no file named like the paper, the workbook (*.xlsx), or any .env / credentials file is in DST.

## 4. Local git repository (no push yet)
```
cd ~/Desktop/rpo-sigma-pendulum
git init -b main
git config user.name "rouroutech"
git config user.email "228438070+rouroutech@users.noreply.github.com"
git add -A
git status --short | head -50
```
The noreply address keeps the personal e-mail out of the public history. Do not commit yet:
report the file count, the size, the privacy hits and anything missing, then stop.

## 5. After the user's go-ahead: first commit and push
```
git commit -m "Initial import: code, configs, pre-registrations and raw results for the RPO sigma study"
git remote add origin https://github.com/rouroutech/rpo-sigma-pendulum.git
git push -u origin main
```
Authentication: check `gh auth status` first. If GitHub CLI is missing or not logged in, ask the user to run
`gh auth login` in Terminal (GitHub.com, HTTPS, log in with a web browser) and wait; do not ask for or handle
a password or token yourself. After the push, report the commit hash (`git rev-parse HEAD`) and the repo URL.

## 4b. Before step 5 (user decision of 2026-12-21)
1. In SRC: append `provenance_correction_2026-12-21.txt` to `results/provenance.txt`
   (`cat provenance_correction_2026-12-21.txt >> results/provenance.txt`), then copy the updated
   `results/provenance.txt` to DST. Do not copy the correction file itself or `provenance_append_2026-12-21.txt`.
2. Do not copy `cloud/run_pendulum.sh` (duplicate) or `docs/analyse.py` (superseded draft).
3. Commit without README.md; it will be added in a later commit.
4. Show `tail -12 results/provenance.txt`, then go on to step 5.
