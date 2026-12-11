# brbwarm — warm-starting an EMO from an engineer's interview

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25051848.svg)](https://doi.org/10.5281/zenodo.25051848)

A simulation study of population initialisation for evolutionary
multiobjective optimisation. An engineer who has built things answers a
structured interview about how a design problem behaves: which way each
variable pushes each output, where outputs mostly landed, what they change
first when a design fails, which combinations surprised them. The answers,
and nothing else, become a belief rule base. The initial population is walked
off the rule base's own predictions, without spending an evaluation. The
question is how much of a head start that gives an optimiser under a small
evaluation budget, compared with a cold start, and compared with the same
interview answered at random.

## Design

| Path                    | Responsibility                                                                                                                                                                                                                         |
| ----------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `src/brbwarm/problem/`  | DESDEO's engineering test problems, read on the unit cube, and the stored reference fronts they are measured against.                                                                                                                  |
| `src/brbwarm/prior/`    | The design history the engineer answers from, the interview and its bluffing control, the rule base built from the answers and combined with desdeo-brb's evidential reasoning, the walk that reads a population off it, and the arms. |
| `src/brbwarm/glue/`     | The only place plain numpy arrays become DESDEO `Problem` and population objects, and the one function that runs an optimiser to an evaluation budget.                                                                                 |
| `src/brbwarm/metrics/`  | IGD, hypervolume, additive epsilon and feasible share per generation, and set coverage between two runs per generation.                                                                                                                |
| `src/brbwarm/harness/`  | The sweep, the report, seed derivation, provenance, and the command line.                                                                                                                                                              |
| `src/brbwarm/config.py` | The sweep's settings, read from a file.                                                                                                                                                                                                |

Two invariants the code is built to hold:

- **No solution reaches the rule base.** The engineer's history is drawn from
  the problem without reference to any optimum, the engineer keeps only coarse
  answers from it, and nothing from any optimisation run reaches the rule
  base. The bluffing arm answers the same questions at random and is the
  control for the form of the knowledge against its content.
- **The initial population is the only manipulated variable.** Population
  size, evaluation budget and every operator setting are identical across
  arms, and every optimiser runs at the population size the reference-vector
  lattice realises for the problem, so equal generations are equal
  evaluations.

Nothing numerical is a constant of the code: problems, optimisers, population
sizes, the budget, the seeds, the arms and the interview's settings are all
inputs read from the configuration.

## Dependencies

Two libraries, pinned to release tags on GitHub:

- DESDEO, tag `v2.8.0` (`industrial-optimization-group/DESDEO`): evolutionary
  multiobjective optimisation
- desdeo-brb, tag `v1.1.0` (`gialmisi/desdeo-brb`): belief rule bases and the
  evidential reasoning combination

Python 3.12, managed with `uv`.

```sh
uv sync          # creates .venv with both libraries at the pinned tags
uv run pytest
uv run ruff check . && uv run mypy
```

`uv sync` resolves `desdeo` and `desdeo-brb` from the tags given in
`[tool.uv.sources]` in `pyproject.toml`; `uv.lock` records the commit each tag
resolved to. The conda environment in `workflow/envs/brbwarm.yaml` pins the
same commits by SHA, for runs under `snakemake --use-conda`. To develop
against a working copy of either library, point its `[tool.uv.sources]`
entry at the checkout (`{ path = "...", editable = true }`); results produced
that way record the checkout's commit, marked `-dirty` when it has
uncommitted changes.

## Reproducing the paper

Three commands. Each reads and writes files, so a sweep can be rerun in part
and its report regenerated from the stored results.

**Fronts.** A problem's reference front is approximated once by pooling long
runs of three optimisers, and stored under `data/reference_fronts/` with a
record of what produced it. The fronts the paper used are in the repository;
regenerate one only knowing that every measurement against it changes:

```sh
uv run brbwarm reference-front --problem mcwb_tapered --overwrite
```

**Sweep.** `config/paper.yaml` is the sweep the paper reports: twelve
problems, NSGA-III, NSGA-II and IBEA at their DESDEO defaults, population
sizes 105 and 42, 1050 evaluations, twenty seeds, and the arms cold,
interview and bluffing. The workflow runs one job per cell, a problem at one
optimizer and one population size, and then the report:

```sh
uv run snakemake --snakefile workflow/Snakefile --cores 8              # development environment
uv run snakemake --snakefile workflow/Snakefile --cores 8 --use-conda  # pinned environment
```

Each cell lands as `results/paper/<optimizer>_p<population>/<problem>.json`,
holding per arm and seed the trajectories of every indicator over
generations, the feasible share, the coverage against the cold arm in both
directions, the head start and the catch-up generation, plus the
configuration and the library versions that produced it. Results are not
under version control; the fronts are. A single cell can be run from the
shell without the workflow:

```sh
uv run brbwarm sweep --config config/paper.yaml --out results/paper \
    --algorithm nsga3 --population 105 --problems rocket
```

Under `--use-conda` the libraries resolve from the commits pinned in
`workflow/envs/brbwarm.yaml`; anything reported comes from that
environment, never from the editable checkouts.

**Report.** The workflow ends with it, and it can be remade from stored
results at any time:

```sh
uv run brbwarm report --results results/paper --out results/paper/report
```

It writes `tables.md`, the counts of significant wins and losses over problems
per optimiser, population and comparison, with the per-problem signs, and
one figure per optimiser and population with the median trajectory and
interquartile band of each arm.

**Explanation.** One cell can be read back to the engineer through their own
rule base: where the good designs are, which stated effects hold among
them, what the rule base expected of chosen designs, and one final design
against the seed the engineer's knowledge would have built, with the
bluffer's reading beside it.

```sh
uv run brbwarm explain --config config/paper.yaml --problem mcwb_tbeam --seed 1 \
    --variables "weld height,weld length,beam height,beam thickness" \
    --outputs cost,deflection --variable-scale 1000 --variable-unit mm \
    --out results/paper/explain_tbeam.md
```

**Paper artefacts.** The wins table as LaTeX and one trajectory figure per
configured population and indicator, one panel per problem: for one
optimizer, medians with interquartile bands and the per-problem outcome in
the panel titles; for several optimizers, medians only with one line style
each. Both read the same result files as the report. `config/exhibits.yaml` names the caption and the figures, and
the workflow writes them under `results/paper/exhibits/`. By hand:

```sh
uv run brbwarm table --results results/paper --out results/paper/exhibits/wins.tex
uv run brbwarm figure --results results/paper --algorithm nsga3,nsga2,ibea \
    --population 105 --indicator hv --out results/paper/exhibits/nsga3-nsga2-ibea_p105_hv.pdf
```

**Supplement.** The supplementary material as one Markdown document:
the settings and pinned environment, the reference fronts with their
hypervolume, the full wins and per-problem tables, the report's trajectory
figures, the final IGD per problem, the fallbacks to a cold draw, the
transcripts and readings of the front listed in `config/exhibits.yaml`, and
a check on the simulated engineer: `config/checks.yaml` is the paper's sweep
with one more arm, which seeds the population with the feasible designs of
the history itself, run into `results/paper/checks/` and reported in the
supplement only. The workflow writes the supplement under
`results/paper/supplement/` and converts it to PDF
with pandoc when pandoc is installed; without pandoc the Markdown is the
deliverable. By hand:

```sh
uv run brbwarm supplement --config results/paper/resolved_config.yaml \
    --exhibits config/exhibits.yaml --results results/paper \
    --env workflow/envs/brbwarm.yaml --out results/paper/supplement/supplement.md
```

The supplement document that accompanies the paper is written in LaTeX by
hand; its tables and figures are not. `brbwarm supplement-latex` writes them
as fragments into `results/paper/supplement/latex/`, from the same results
and functions: the settings, a worked example of how the rule base reads one
design and a figure of the walk (both configured in `config/exhibits.yaml`),
the problems, the full results, the check, the transcripts and the reading
of the front. The directory is then copied next to the document. By hand:

```sh
uv run brbwarm supplement-latex --config results/paper/resolved_config.yaml \
    --exhibits config/exhibits.yaml --results results/paper \
    --checks results/paper/checks --out results/paper/supplement/latex
```

**Transcript.** The interview behind one repetition, and the rules it
became, written out as a table. `config/exhibits.yaml` lists the transcripts
the paper includes, and the workflow generates them beside the report from
the same seeds as the sweep. The same command runs by hand:

```sh
uv run brbwarm transcript --config config/paper.yaml --problem mcwb_tbeam --seed 1 \
    --variables "weld height,weld length,beam height,beam thickness" \
    --outputs cost,deflection --variable-scale 1000 --variable-unit mm \
    --output-scale 1,1000 --output-unit ",mm" \
    --out results/paper/transcript/mcwb_tbeam_seed1.tex
```

Pass `--format markdown` to read it in the terminal, and `--bluffing` for
the same questionnaire answered at random.

## The interview

The questions, and what each yields, are listed in the docstring of
`brbwarm.prior.interview`. Every question is about past attempts, never about
wants, so the answers would be the same whatever the engineer wished for; a
control question at the end checks exactly that. The simulated engineer
answers from a design history: the better half of a modest number of
feasible attempts, plus raw attempts that broke a constraint. Every answer is
coarse, as a person's would be: three-level words, a frequency in three words,
a band, a count.
