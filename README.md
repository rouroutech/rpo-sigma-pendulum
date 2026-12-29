# RPO vs PPO on Pendulum-v1: does RPO's advantage come from keeping σ high?

BIOE70077 coursework. This repository holds the code, configurations, pre-registrations, raw
TensorBoard logs and derived results for three linked experiments on Pendulum-v1, built on
[CleanRL](https://github.com/vwxyzjn/cleanrl):

1. **Reproduction** of RPO vs PPO (Rahman & Xue, 2022, arXiv:2212.07536, Fig. 3).
2. **σ-floor study** (pre-registered): is keeping PPO's action standard deviation σ high
   *enough* to recover RPO's advantage?
3. **Necessity check** (pre-registered addendum): with σ fixed at the same low value for both,
   does RPO still beat PPO?

All runs: 1,000,000 steps requested (999,424 trained), seeds 1–5, CPU, CleanRL defaults otherwise
(see [hyperparameters.md](hyperparameters.md)). 50 reported runs in total.

## Main results

Primary metric for studies 2 and 3: deterministic evaluation return (20 episodes, action = μ,
frozen observation statistics). Mean ± 95% t-CI half-width over 5 seeds. Full tables are in the CSV
files named below; this summary does not replace them.

| Study | Result | Source |
|---|---|---|
| Reproduction | Final training return: RPO −153.0 ± 5.6, PPO −1009.0 ± 202.5 | `figures/final_summary.csv` |
| σ-floor, H1 (floor 1.42 recovers ≥ half the gap) | Gap closure G = 0.99 [0.95, 1.03]: **supported** | `figures_mech/gap_closure.csv` |
| σ-floor, H2 (return does not fall as the floor rises) | PPO −1015.7 ± 234.9, floor 0.35 −214.5 ± 97.0, 0.71 −146.5 ± 42.1, 1.42 −149.1 ± 45.5; no step falls with non-overlapping CIs: **not rejected** | `figures_mech/group_summary.csv` |
| Necessity, informativeness | PPO at σ = 0.10: −1128.0 ± 77.6 (< −578.4): **informative** | `figures_nec/necessity_summary.csv` |
| Necessity, H3 (α = 0.05, α/σ = 0.5) | D = R_RPO − R_PPO = 2.5 ± 31.0 (< 437.3, CI excludes it): **supported** | `figures_nec/necessity_summary.csv` |
| Necessity, secondary (paper's α = 0.5) | D = −311.6 ± 80.9; update impaired (clipfrac 0.890 ≥ 0.60), so attributed to a failed update | `figures_nec/update_diagnostics.csv` |

Reading, as pre-registered: keeping σ at RPO's level recovers almost all of RPO's advantage, and
with σ held equal and low (0.10) the advantage disappears. Together this is consistent with RPO's
advantage on Pendulum-v1 depending on maintaining σ. It holds for this environment and, for the
necessity check, for σ = 0.10 only; the primary necessity group uses α = 0.05, so it concerns a
perturbation of the same relative size (α/σ), not α = 0.5 itself. Why RPO's σ rises in the first
place is not tested here.

Two post-hoc additions (not pre-registered): a paired analysis in `results/paired_floor.csv`, and a
uniform random-policy reference, −1229.6 ± 115.7 (95% t-CI over five sets of 20 evaluation episodes,
same reset seeds as the trained policies), in `results/random_reference.csv`.

## My contribution and inherited code

Inherited, unchanged: CleanRL's `ppo_continuous_action.py` and `rpo_continuous_action.py`
(commit `fe8d8a03`), the PPO and RPO algorithms (Schulman et al., 2017; Rahman & Xue, 2022), and the
Pendulum-v1 environment (Gymnasium).

My own work: the research question and the two pre-registered experiments (σ floor, σ fixed);
the changes in `ppo_mech_continuous_action.py` (σ floor, shared rollout/update σ, final evaluation
with frozen observation statistics, σ logging) and `ppo_nec_continuous_action.py` (σ ceiling); the
choice of σ levels from the reproduction runs; the analysis and check scripts; the equivalence checks
showing the modified scripts reproduce the originals exactly; and all runs, records and results here.
Every change to CleanRL code is marked `# MECH` or `# NEC` in the source.

## Repository layout

| Path | Contents |
|---|---|
| `cleanrl/ppo_continuous_action.py`, `cleanrl/rpo_continuous_action.py` | Original CleanRL scripts, byte-identical to commit `fe8d8a03c41a7ef5b523e2e354bd01c363e786bb` |
| `cleanrl/ppo_mech_continuous_action.py` | PPO with optional RPO perturbation (`--rpo-alpha`), σ floor (`--sigma-min`) and final evaluation; changes marked `# MECH` |
| `cleanrl/ppo_nec_continuous_action.py` | Copy of the mech script plus a σ ceiling (`--sigma-max`); changes marked `# NEC` |
| `cleanrl/LICENSE_CleanRL` | CleanRL's MIT licence |
| `run_pendulum.sh`, `run_mech.sh`, `run_necessity.sh` | Launch scripts used for the reported runs |
| `export_tb.py` | TensorBoard logs → long-format CSV |
| `analyse.py`, `analyse_mech.py`, `analyse_necessity.py` | Analysis for the three studies (figures and tables) |
| `choose_sigma_min.py` | Computes the three σ floors from the reproduction runs |
| `check_equivalence.py` | Compares two runs episode by episode |
| `scripts/` | `run_from_config.py` (launch from a config), `clipfrac_reference.py`, `compare_runs_all_tags.py`, `paired_analysis.py`, `random_reference.py` (random-policy reference), `plot_fig1_fig2.py`, `plot_learning_curves.py` (paper figures) |
| `configs/` | One JSON per experiment with every argument, script path and sha256; `sigma_min.json` |
| `PREREGISTRATION.md`, `PREREG_ADDENDUM.md` | Pre-registrations (fixed 6 and 20 December 2026, before the respective runs) |
| `HOWTO_*.md` | Step-by-step instructions followed for each stage |
| `hyperparameters.md` | All settings, shared and per experiment |
| `results/` | Run manifests, console logs, exported scalars, `provenance.txt`, check outputs |
| `runs/` | Raw TensorBoard logs (and `eval_summary.json`) of the 50 reported runs |
| `runs_smoke/` | Short smoke and equivalence-check runs; not used in any reported result |
| `figures/`, `figures_mech/`, `figures_nec/` | Figures and tables written by the analysis scripts |
| `paper_figures/` | Figures 1–3 as they appear in the paper |

## Reproducing

Tested with Python 3.10.22 on macOS 15.5 (Apple M2, CPU only). From the repository root:

```bash
python3.10 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
```

No dataset is needed: Pendulum-v1 ships with Gymnasium 0.29.1 and is created by the scripts.

The training scripts run directly from `cleanrl/`; CleanRL itself does not need to be installed.
`requirements.txt` is the full `pip freeze` of the environment used; the packages the code uses
are torch 2.4.1, gymnasium 0.29.1, numpy 1.26.4, tensorboard 2.21.0, tyro 1.0.17, pandas 2.3.3
and matplotlib 3.10.9.

**Training** (about 6 minutes per run on the machine above when run alone, about 5 hours for all 50 runs in sequence; running two at once slows each run):

```bash
python scripts/run_from_config.py configs/mech_floor100.json            # all 5 seeds
python scripts/run_from_config.py configs/mech_floor100.json --seeds 1  # one seed
python scripts/run_from_config.py configs/mech_floor100.json --dry-run  # print commands only

for c in configs/{ppo_1m,rpo_1m}.json configs/mech_*.json configs/nec_*.json; do   # every reported run
  python scripts/run_from_config.py "$c"
done
```

`configs/mech_floor*.json` use the σ floors in `configs/sigma_min.json`, which
`choose_sigma_min.py` computes from the reproduction runs (`--csv results/scalars.csv`).

`run_from_config.py` refuses to run if the script's sha256 differs from the one in the config.
The original runs were launched with `run_pendulum.sh` (seeds 2–5; seed 1 was run by hand with the
commands in `results/provenance.txt`), `run_mech.sh` and `run_necessity.sh`; the configs were
written afterwards and checked against the hyperparameters logged in every run.

**Analysis** (from the logs in `runs/`, no training needed):

```bash
python export_tb.py --runs runs --include _1m  --out results/scalars.csv
python export_tb.py --runs runs --include mech_ --out results/scalars_mech.csv
python export_tb.py --runs runs --include nec_  --out results/scalars_nec.csv
python analyse.py --csv results/scalars.csv --outdir figures
python analyse_mech.py --runs runs --csv results/scalars_mech.csv --outdir figures_mech
python analyse_necessity.py --runs runs --csv results/scalars_nec.csv --mech-per-seed figures_mech/per_seed.csv --outdir figures_nec
python scripts/paired_analysis.py --per-seed figures_mech/per_seed.csv --out results/paired_floor.csv
python scripts/random_reference.py --out results/random_reference.csv
python scripts/plot_fig1_fig2.py --outdir paper_figures
python scripts/plot_learning_curves.py --out paper_figures/fig3.pdf
```

Training is deterministic on a given machine (`torch_deterministic`, CPU): reruns reproduced the
logged returns exactly (see `results/provenance.txt`). Other hardware or library versions may give
different numbers.

### Figures and tables in the paper

Run the commands from the repository root, after the analysis commands above.

| Paper item | Produced by | File |
|---|---|---|
| Fig. 1 (scaled reproduction) | `python scripts/plot_fig1_fig2.py --outdir paper_figures` | `paper_figures/fig1.pdf` |
| Fig. 2 (σ floor) | same command as Fig. 1 | `paper_figures/fig2.pdf` |
| Fig. 3 (learning curves) | `python scripts/plot_learning_curves.py --out paper_figures/fig3.pdf` | `paper_figures/fig3.pdf` |
| Table I (conditions), Table II (hyperparameters) | written by hand from the configs | `configs/`, `hyperparameters.md` |
| Table III, returns and G | `analyse_mech.py` (command above) | `figures_mech/group_summary.csv`, `figures_mech/gap_closure.csv` |
| Table III, fixed σ and D | `analyse_necessity.py` (command above) | `figures_nec/necessity_summary.csv` |
| Final training returns (Sec. V-A) | `analyse.py` (command above) | `figures/final_summary.csv` |
| Clip fractions (Sec. V-C) | `analyse_necessity.py` (command above) | `figures_nec/update_diagnostics.csv` |
| Random-policy reference (Sec. V-C) | `python scripts/random_reference.py --out results/random_reference.csv` | `results/random_reference.csv` |

## Known limitations

- One environment (Pendulum-v1) and 5 seeds per group; the source paper used many environments and 10 seeds.
- 1M steps, CPU, CleanRL defaults; no hyperparameter tuning for any group.
- The σ floors match RPO's late-training σ level, not its trajectory (floor 1.42 starts above RPO's initial σ of 1.0).
- The necessity check uses one fixed σ (0.10), at which both methods fail to learn; it does not test whether the perturbation helps at intermediate σ.
- The primary necessity group scales α to keep α/σ = 0.5; it says nothing about α = 0.5 at σ = 0.10, where RPO's update fails.
- The necessity check was designed after seeing the σ-floor results; it was pre-registered before its own runs.
- Why RPO's σ rises during training is not tested.
- Deterministic reproduction is shown on one machine only.

## Records and checks

`results/provenance.txt` (append-only) records software versions, script sha256 values, how the
CleanRL commit was identified, every check run, and anomalies with their resolution (for example a
laptop sleep during two runs, shown to have no effect: one run matched its identical reproduction run, the other was rerun and matched exactly). The run manifests
`results/run_manifest*.csv` list every reported run with start and end time and exit code.

Checks include: the mech and nec scripts reproduce the original CleanRL scripts exactly on every
logged scalar (`results/equivalence_all_tags.txt`); mech_ppo / mech_rpo reproduce ppo_1m / rpo_1m
for all 10 runs at 1M steps; the clipfrac reference values used by the update-health rule are
recomputed in `results/clipfrac_reference.csv`.

Log files and manifests contain the host name and local paths of the machine used; TensorBoard
event file names contain the host name. They are kept unchanged as part of the record.

## Licence and attribution

The two original CleanRL scripts and the parts of the mech and nec scripts taken from them are
© 2019 CleanRL developers, MIT licence (`cleanrl/LICENSE_CleanRL`).
The rest of this repository is released under the MIT licence (`LICENSE`).

Schulman, J. et al. (2017). Proximal Policy Optimization Algorithms. arXiv:1707.06347.

Rahman, M. M. and Xue, Y. (2022). Robust Policy Optimization in Deep Reinforcement Learning.
arXiv:2212.07536.

Huang, S. et al. (2022). CleanRL: High-quality Single-file Implementations of Deep Reinforcement
Learning Algorithms. Journal of Machine Learning Research 23(274).

## Generative AI acknowledgement

| Tool | Built by | Obtained from | Used for |
|---|---|---|---|
| Claude (Claude Opus 5.6), claude.ai chat and projects | Anthropic | https://claude.ai | finding and checking literature; discussing experimental design; drafting the pre-registration documents, this README, configs and other repository documentation; drafting and reviewing parts of the training, analysis, plotting and check scripts; checking pre-registrations against results; preparing section outlines; drafting, revising and proofreading wording for parts of the paper; reviewing the clarity and consistency of its reasoning; checking citations and bibliography entries |
| Claude Code 2.1.337, agent (model: Claude Opus 5.5) | Anthropic | VS Code extension, Visual Studio Code Marketplace | understanding the training code; reviewing and editing code, analysis and plotting scripts; launching training runs at my direction; exporting TensorBoard logs; running analysis scripts; recording provenance; setting up and updating this repository |
| Claude Docs | Anthropic | built into claude.ai | planning documents, paper outlines and a revision checklist; not used for code, runs or results |

No plugins or MCP servers from third parties were used. No passwords or credentials were given to
these tools; GitHub access was set up by me directly in the terminal.

No result reported here was produced by an AI tool: every number comes from a logged run and a
script in this repository. I reviewed the AI-assisted code and text and made the research decisions
myself. I confirm that the submitted work is my own and that every reported result comes from my own
logged runs, including those launched by Claude Code at my direction. I did not collaborate with anyone on this work.
