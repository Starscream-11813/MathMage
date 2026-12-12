# Reproducing and inspecting MathMage

This release contains the research implementation, the three model-team configurations, frozen dataset registries, statistical analysis code, aggregate result snapshots, the artifacts that the later waves fitted and froze, and the source hashes that the study recorded. Commands below run from the repository root in an activated Python environment. Python 3.11 or later is required.

## What can run immediately

Install the package with `python -m pip install -e '.[dev]'`, then run `python -m pytest`. The tests exercise inference, calibration, policy decisions, answer grading, separation of reference answers from prompts, checkpoint integrity, and resource accounting. The mock walkthrough in the README uses the bundled registry; `--no-public-logs` keeps calibration from downloading external model responses. Synthetic outcomes check execution and are not measurements of language-model performance.

`python scripts/verify_provenance.py` checks the release against the hashes recorded by the study's frozen plans and manifests (see [Source provenance and release edits](#source-provenance-and-release-edits)).

`python analysis/prop2_check.py` compares the repeated-author evidence calculation with its closed form. It requires no recorded model responses.

Three figure commands use only the included aggregate JSON snapshots:

```bash
python analysis/fig_frontier.py --draft
python analysis/fig_cost.py --draft
python analysis/fig_v6.py --draft
```

They write PNG and PDF previews to `results/figures/`. These commands redraw existing estimates; they do not recompute confidence intervals from individual responses. Draft mode uses Matplotlib and needs no TeX installation. Publication typography additionally requires LuaLaTeX, installed Latin Modern OpenType fonts, and `python -m pip install -e '.[figures]'` followed by `python scripts/build_fonts.py`. The font builder creates local derivatives; generated fonts are not distributed here.

These checks were run with Python 3.13 on Windows: the 400 tests pass, the four-command mock walkthrough completes, the three figures redraw, and all 45 recorded bindings reproduce.

## Code and experiment map

| Component | Implementation |
|:---|:---|
| Answer posterior, author reliability, response dependence, and zone estimates | `mathmage/team/posterior.py` |
| Value-of-computation policy and stopping | `mathmage/team/policy.py` |
| Agent orchestration and evidence updates | `mathmage/team/engine.py` |
| Calibration and development-selected artifacts | `mathmage/experiments/offline.py`, `mathmage/psychometrics/` |
| Prompts and hint checks | `mathmage/prompts/`, `mathmage/scaffolds/` |
| Answer extraction, equivalence, and grader-only vault | `mathmage/grading/` |
| Executed program checks | `mathmage/tools/` |
| Paired estimates and clustered bootstrap statistics | `mathmage/analysis/`, `analysis/` |
| First paid wave of the SAT-style team: calibration, E1, ablations, ZPD continuations | `scripts/run_paid_program.py`, with `run_e1_sat.py`, `run_ablations.py`, `run_zpd.py` |
| Open-weight team: launcher, effort-selection protocol, training-only pilot | `lanes/open_weight/run_lane.py`, `PROTOCOL.md`, `pilot_effort.py` |
| Additional contests and matched baseline comparisons | `scripts/v4_followup.py`, `v5_followup.py` |
| Fresh-set replication, response banks, hint trial, and refitting | `scripts/v6_followup.py`, `v6_fit.py` |
| Program-augmented baseline comparisons on the fourth wave | `scripts/v7_parity.py` |
| Program-augmented baselines on the remaining sets (second parity follow-up) | `scripts/v8_parity.py`, `v8_worker_guarded.py` |
| Priced peer revision: the MathMage-D policy, and the fit of its revision term and price | `scripts/v8_mathmage_d.py`, `v8_fit_d.py` |
| Fifth wave: registry builder, driver, and the second batch's plan freeze | `scripts/v8_data.py`, `v8_fresh.py`, `v8_prereg_c.py` |
| Nine published baselines and the graded-help trial (third follow-up) | `scripts/v9_wave.py`, `v9_fit.py`, `v9_prompts/` |
| Grading audit: re-grading, the overlay of corrected rows, and audited analysis runs | `analysis/grading_audit.py`, `run_audited.py`, `run_audited_root.py` |
| Robustness checks: value floor, stability of the price's knee rule, stage-0 decisions, the fifth wave's weighting | `analysis/checks/` |
| Source hashes recorded by the plans and manifests | `results/provenance.json`, `scripts/verify_provenance.py` |

The `v4`–`v9` filenames retain the study-wave identifiers used by saved plans and manifests: `v8` is the second parity follow-up (plan v8a) and the fifth wave (plans v8b and v8c, one per batch), and `v9` is the third follow-up (plan v9a ran fitting calls on the fourth wave, from which CISC's temperatures were fitted; plan v9b ran the fifth-wave comparisons and the graded-help trial). They share helpers, so the earlier drivers remain dependencies of the later ones. `scripts/v9_mathmage_h.py` is a dependency of `v9_fit.py`; the variant it defines was left out of plan v9b and is not part of the paper. The copies of `mathmage/` in `lanes/open_weight/` and `lanes/sat26/` preserve each team's implementation and configuration. They share data and run locations with the root package. Run the lane-selecting drivers in separate Python processes to avoid mixing imported packages. `lanes/open_weight/PROTOCOL.md` records why that lane replaced the Qwen3-32B roster, the effort-selection rule declared before its pilot, and the lane's four operational code differences from the root package.

## Data and provenance

| Directory | Contents |
|:---|:---|
| `data/registry/` | Original problem registry, family/split assignments, named subsets, data card, and answer vault |
| `data/registry_ext/` | Additional MathArena contest problems and source/hash manifest |
| `data/registry_v6/` | 187-problem fresh-set registry, source transcriptions, exclusions, curation overrides, and hash manifest |
| `data/registry_v8/` | The fifth wave's first batch, 117 problems from the Purple Comet Math Meet 2026, HMMT November 2026's Guts round, the 28th Philippine Mathematical Olympiad, the New York State Math League 2026, and the Caltech Math Meet 2026: transcriptions, exclusions, and hash manifest |
| `data/registry_v8c/` | Its second batch, 27 problems from HMMT November 2026's General, Theme, and Team rounds |
| `results/tables/` | Aggregate estimates, contrasts, calibration diagnostics, and frontier summaries for every wave and follow-up, computed with the audited grades; `v8_wave5_units/` and `v9_units/` hold every method's per-problem outcomes on the fifth wave |
| `results/artifacts/` | MathMage-D's fitted revision term and prices, and CISC's temperatures, as the plans bound them |
| `results/checks/` | Outputs of the robustness checks in `analysis/checks/` |
| `results/grading_audit/` | The grading audit's summary and per-program report |

Each registry keeps `items.parquet` separate from `answers.parquet`. Agents receive restricted item views; reference answers and source solutions are used by the grader. Keep these boundaries when extending an experiment.

The bundled registry is the reference for this release. `scripts/build_registry.py` rebuilds the original suite from public sources and can download datasets and an optional embedding model. `scripts/v4_data.py` builds the extension. `scripts/v6_data.py` builds the fresh set from the included transcriptions, and `scripts/v8_data.py` builds the fifth wave's two batches from theirs, screening them against every earlier wave's problems as well, the fourth wave's excluded transcriptions included. Inspect each script before rebuilding: upstream revisions and optional similarity backends can change families, split assignments, and file hashes. The original builder uses a 0.92 similarity threshold; the extension and fresh-set builders use their manifest-recorded 0.85 rule. These are distinct construction stages.

Source attribution is retained in registry records, transcriptions, manifests, and loader code. The project MIT license covers the implementation; benchmark problems, solutions, and source materials retain their upstream terms. See the MathArena dataset identifiers and official competition URLs recorded with the data, TheoremQA provenance in `mathmage/data/loaders.py`, and the MATH-500 source identifier there. The Dynamic Cheatsheet prompts in `scripts/v9_prompts/` are that method's released prompts, kept under their MIT license (`LICENSE_dynamic_cheatsheet.txt`).

## Statistical recomputation and recorded runs

The release does not include raw live response archives, provider caches, account records, or original execution logs. Aggregate JSON files preserve the reported estimates but are insufficient for rerunning the full statistical analysis. For that, the analysis scripts require the corresponding agent records, graded rows, manifests, calibration observations, and fitted artifacts in the historical layout:

```text
runs/live_20261018/
├── program_v3/       # Original SAT-style study and offline_sat/
├── program_open/     # Open-weight study and offline_open/
├── program_v4/       # Additional contests and baselines
├── program_v5/       # Completed baseline matrix
├── program_v6/       # Fresh replication, mechanisms, offline_sat26/, refitted artifacts
├── program_v7/       # Program-augmented baselines on the fourth wave
├── program_v8/       # Second parity follow-up, the fifth wave, and MathMage-D's artifact
├── program_v9/       # Published baselines, the graded-help trial, and CISC's artifact
└── grading_audit/    # The audit's corrected rows (overlay.json) and logs
```

The core dependency order is `analysis/results.py`, `v4_results.py`, `v5_results.py`, `v6_results.py`, `v7_results.py`, `v8_results.py`, then `v9_results.py`. Importing `v6_results.py` installs the grading audit, so every script that imports it reads audited grades; scripts that grade answers without it run under `analysis/run_audited.py`, for example `python analysis/run_audited.py analysis/v9_results.py --package sat26`. Auxiliary scripts inspect stopping, calibration, agreement, hint strata, cutoff-sensitive subsets, latency, and the robustness checks in `analysis/checks/`. `fig_zpd.py` and `fig_zpd_v6.py` also require fitted artifacts and training evidence from the recorded runs. The historical driver `mocktest` subcommands require saved source states and plans, so they are not part of the self-contained walkthrough. The frozen drivers `scripts/v8_fit_d.py`, `v9_fit.py`, and `v9_wave.py` import analysis modules from the development directory `paper/`; set `PYTHONPATH=analysis` when running them here.

**Grading audit.** Under heavy parallel load, the fourth wave's grading guard graded some right answers wrong, and the frozen numeric check accepts an infinite answer for any finite reference answer. `analysis/grading_audit.py` re-grades every recorded answer with the frozen grader in an unguarded child process, writes the corrected rows to `runs/live_20261018/grading_audit/overlay.json` (the recorded files stay untouched), and serves them to every analysis. Of 154,249 re-graded answers, 475 moved from wrong to right and 80 infinite answers from right to wrong; five fallback answers were re-chosen (`results/grading_audit/report.json`). Every table in `results/tables/` uses the corrected grades.

## Source provenance and release edits

Before their first model call, the study's plans and manifests recorded SHA-256 hashes of what they would run: each team package's protocol digest (every `.py` file of the package except five presentation-only modules, `analysis/style.py`, `diagram.py`, `concepts.py`, `figures.py` and `atlas.py`), the drivers, the model configurations, and the registries, and, from the fifth wave on, the fitted artifacts, the grading audit module, and the Dynamic Cheatsheet prompts. `results/provenance.json` lists the 45 bindings that this release reproduces, and `python scripts/verify_provenance.py` recomputes them; each package digest comes from that package's own `_protocol_digest()`. Every frozen source therefore ships byte for byte, original development comments included, and `.gitattributes` stops Git from rewriting line endings. The manifest's `not_reproduced` entries name what the release cannot match: the pilots and the first paid program ran earlier code, `configs/budget.yaml` gained spending lines between waves, plan v9a's driver was extended before plan v9b froze, and some digests refer to files inside the run directories.

Only files outside every recorded binding differ from the development tree:

- **Presentation-only modules** in all three packages: comments on the palette and the drawing primitives. The root package's `analysis/style.py` also falls back to DejaVu fonts in draft mode when the Latin Modern TrueType faces have not been built.
- **Analysis scripts**, moved from the development tree's `paper/` directory to `analysis/`. They write to `results/` instead of `paper/out/`, `fig_zpd.py` labels models without the manuscript's logo files, and `fig_frontier.py` is new: it redraws the frontier from its bundled snapshot. The robustness checks come from the development tree's `paper/review2/` and write to `results/checks/`; they and `v8_latency.py` locate the repository relative to themselves, and the two newer frontier scripts name their copy option `--copy-to`. `v8_macros.py` and `v9_macros.py` write the paper's numbers and tables into a LaTeX source named on the command line; the manuscript's teaser builders are not included.
- **Budget files.** `configs/budget.yaml` and the two lane copies carry every wave's spending lines, with shortened comments.
- **Three test fixtures**, which stub the optional public-log download and pin the budget that a test asserts, so the suite runs offline.

The frozen drivers' docstrings, and the analysis plans they record, still name development paths such as `paper/v4_results.py`, `paper/v8_results.py`, and `paper/grading_audit.py`; they correspond to the same files under `analysis/`. `analysis/grading_audit.py` is itself bound by plans v9a and v9b, so it ships unchanged, its own development references included. `scripts/v6_worker_guarded.py` and `v8_worker_guarded.py` start their grading children with the Windows-only flag `subprocess.CREATE_NO_WINDOW`, as they ran; on Linux or macOS, drop that argument before rerunning those workers. A new live study must freeze new plans and artifacts; no historical hash check is bypassed.

## New live experiments

Mock mode is the default in the general-purpose runners. For a new live study, set `OPENROUTER_API_KEY` in the environment and inspect `python scripts/preflight.py --help`. Model identifiers, provider pins, prices, and budget lines describe the recorded study; they are historical configuration, not a guarantee of current endpoint availability or pricing. The root configuration also retains the earlier Qwen comparison setup; the paper's open-weight team is configured in `lanes/open_weight/configs/models.yaml`.

The general-purpose live runners use `--live --estimate` to create an itemized plan and require its `--approved-plan` identifier before execution. Calibration and evaluation must use compatible runtime and source metadata. Historical follow-up drivers are orchestration code for the saved study layout, rather than a one-command fresh reproduction.

Generated-code checks use the selected Docker sandbox or an explicitly chosen local-process backend. `auto` does not silently fall back to local execution. The local backend is a limited process-isolation option. Use `--help` on the runner to inspect sandbox and resource settings; the mock walkthrough does not require a paid provider or a prepared Docker image.
