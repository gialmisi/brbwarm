# brbwarm — warm-starting an EMO from a belief-rule-base prior

A simulation study of population initialization for evolutionary multiobjective
optimization. When qualitative knowledge about a problem is encoded as a small
belief rule base and used only to build the initial population, how much does it
accelerate convergence compared with a cold Latin-hypercube start, and how does
that benefit depend on the quality and coverage of the encoded knowledge?

The interesting quantity is not whether a good prior helps, but the mapping from
prior quality and coverage to convergence benefit: its shape, its ceiling, and
the manner it degrades as the encoded knowledge becomes partial or wrong.

## Design

Six responsibilities joined by data contracts, so any piece respecting a
contract can be swapped out:

| Path | Responsibility |
|---|---|
| `src/brbwarm/problem/` | A tunable three-objective family with an analytically known front, Pareto set, and cell-level oracle. The oracle is the ground truth any prior is scored against. |
| `src/brbwarm/prior/` | The rule-set data contract, the generators that produce rule sets of controlled quality and coverage, and the belief-rule-base facade that turns a rule set into sampled decision vectors. |
| `src/brbwarm/glue/` | The only place plain numpy arrays become DESDEO `Problem` and population objects. |
| `src/brbwarm/harness/` | Seed derivation, artifact IO, and the command line the workflow invokes. |
| `src/brbwarm/metrics/` | Convergence indicators against the analytic front, and the overlap measures that quantify prior quality. |
| `src/brbwarm/config.py` | The factor-grid schema. |

Two invariants the code is built to hold:

* **Nothing numerical is a constant.** The problem dimension `n`, the number of
  key variables `K`, the coupling weight `lambda`, the filler weight `epsilon`,
  the population size, and the budget are swept inputs read from `config.yaml`,
  never literals in the source.
* **The initial population is the only manipulated variable.** Population size,
  evaluation budget, and every EMO operator setting are identical across arms.

The computational core is importable and runnable on its own; the workflow only
calls thin command-line entry points, so no experiment logic lives in the
workflow rules.

## Dependencies

Three sibling repositories, checked out next to each other:

```
workspace/
├── xlemoo-brb/     # this repo
├── DESDEO/         # evolutionary multiobjective optimization
└── desdeo-brb/     # belief rule bases (standalone; does not depend on DESDEO)
```

The dependency direction is one-way: this repository depends on both libraries,
and neither library references it. The problem family, the arms, the workflow,
the metrics, and the glue stay here; belief-rule-base-generic code belongs in
`desdeo-brb`, and optimization-generic code in `DESDEO`.

The library boundary is plain numpy: `desdeo-brb` operates on decision vectors in
`[0, 1]^n` as `np.ndarray`, and wrapping those into DESDEO population and problem
objects happens only in `src/brbwarm/glue/`.

Python 3.12 (DESDEO requires `>=3.12,<3.14`), managed with `uv`, as both
libraries are.

## Setup

```sh
uv sync          # creates .venv with both libraries installed editable
uv run pytest
uv run ruff check . && uv run mypy
```

`uv sync` resolves `desdeo` and `desdeo-brb` from the sibling working copies via
the `[tool.uv.sources]` entries in `pyproject.toml`, so local edits to either
library take effect immediately.

## Running the workflow

```sh
uv run snakemake --snakefile workflow/Snakefile --cores 4          # run
uv run snakemake --snakefile workflow/Snakefile -n                 # plan only
```

The grid is `config/config.yaml`; pass `--configfile` to run a different one,
such as the calibration sweep in `config/calibration.yaml`. One job per stage
per cell, where a cell is a
point of `(arm, factor cell, seed)`:

```
config.yaml
  └─ results/{problem}/{algorithm}/{arm}/{cell}/seed-{seed}/initial_population.npz
       └─ .../run_record.parquet  (+ run_provenance.json)
            └─ .../metrics.json
                 └─ results/summary.parquet
```

Optimizers compared at equal generations must also run at equal population
sizes, or they are not on equal evaluation budgets. Reference-vector methods
realize only the counts a simplex lattice produces, so the requested size is
resolved to the nearest of those (over three objectives a request of 100
becomes 105, and the substitution is reported when it happens).

Methods that would accept any size are held to the same lattice. The size
follows from the study, not from whichever optimizers a given sweep contains, so
that a run of one method can be compared with a run of another made separately.

The problem and the optimizer are part of the path rather than only of the
parameters. Two problems, or two optimizers, over the same grid are two sets of
results; keyed by cell alone they would overwrite one another silently. Both are
swept lists, so one sweep can span several and land in one summary.

Each stage persists an explicit artifact, so a cell is reproducible in isolation
and an incremental re-run recomputes only what changed. The `{cell}` component
encodes every factor value and parses back into the cell that produced it, which
is what makes a stale artifact traceable rather than merely stale.

Per-cell settings reach a rule through `params` rather than as a file input.
Editing one configuration value therefore invalidates only the jobs that read it:
changing the algorithm re-runs the search and the metrics but leaves the initial
populations alone, while adding a seed or widening a factor adds cells without
disturbing the ones already computed.

Rules contain no logic. Each shells out to one `brbwarm` subcommand, so the same
cell can be reproduced from the shell:

```sh
uv run brbwarm initial-population --config config/config.yaml \
    --arm cold --cell "$CELL" --seed 1 --out /tmp/init.npz
```

Seeds derive from `base_seed` by hashing the cell coordinates, so cells are
independent and adding a factor to the grid does not renumber existing ones.

## Calibration

`config/calibration.yaml` sweeps the coupling weight, the problem size, and the
budget horizon over the cold baseline alone, to locate a region where the effect
would be measurable: cold start clearly short of the front at the horizon,
neither converged, which leaves nothing to improve on, nor stalled, where both
arms would be equally stuck.

```sh
uv run snakemake --snakefile workflow/Snakefile \
    --configfile config/calibration.yaml --cores 8
uv run brbwarm calibration-report \
    --summary results/calibration/summary.parquet --out <dir>
```

The criterion lives in `brbwarm.metrics.calibration` rather than in the prose of
a report, so a shortlist can be recomputed, and disagreed with, by changing
`--converged-multiple` or `--stalled-improvement`.

A configuration passed with `--configfile` is merged over the one the workflow
declares, and the merged result is written to `<results_dir>/resolved_config.yaml`
and handed to every job. So that file, not the one on the command line, records
what a sweep actually ran with.

Only the cold arm runs. Every other arm needs a prior, which does not exist yet;
the pipeline refuses those arms rather than substituting something arbitrary.

## Two dependency modes

Which mode a run used is not a detail, it decides whether the numbers are
quotable.

**Development (default).** `uv sync` installs `desdeo` and `desdeo-brb` as
editable checkouts of the sibling working copies. Edits to either library take
effect immediately, and the workflow runs in that environment. Convenient, and
deliberately not reproducible: the resolved code is whatever is in those working
trees right now, including uncommitted changes.

**Reported runs.** Anything whose output is intended for the paper must resolve
from pinned specifications. `workflow/envs/brbwarm.yaml` pins both libraries to
full commit SHAs, and every rule declares it:

```sh
uv run snakemake --snakefile workflow/Snakefile --use-conda --cores 4
```

Bump a SHA deliberately and re-run the affected cells. Never let a reported
figure come from an unpinned resolution, and never report a mixture of the two
modes: delete `results/` and re-run rather than topping up pinned results with
development ones.

Every artifact records the version and commit of each library that produced it,
whichever mode it ran in, with a `-dirty` marker when a working copy had
uncommitted changes.

## Sandbox

An interactive way to author a prior yourself and watch what it does:

```sh
uv sync --extra viz
uv run brbwarm sandbox        # http://127.0.0.1:8501
```

Rules are edited as a grid: one row per rule, one column per key variable
holding `low`, `medium`, `high`, or `-` for a variable the rule says nothing
about, plus a consequent per objective and a weight. The grid can be seeded
from the truly efficient regions (as the best a trustworthy expert could do)
or started blank and written by hand. Rules need not name the same variables as
one another.

It then shows the initial population that prior produces beside the one a cold
Latin hypercube gives, with the distance to the front and the mean coupling for
each, and will run the optimizer from both on request.

`brbwarm.sandbox.model` holds everything that is not display, so the same rule
grids and populations can be built from a notebook or a test.

## Dashboard

An interactive view over a results tree, for inspecting where a population sits
relative to the front it is chasing and how fast each arm got there:

```sh
uv sync --extra viz
uv run brbwarm dashboard --results results        # http://127.0.0.1:8050
```

There is one control per field that varies in the tree: the optimizer, the arm,
how many variables the expert commented on, and so on and a note listing what is
held fixed everywhere. 

Runs differing only by seed are one condition, drawn as a single median line
rather than as five: what is being compared is setups. Lines are labelled by
whatever distinguishes them, so pinning a field to one value drops it from the
labels.

Either indicator can be plotted, and the population at any generation is shown
against the analytic front, on the three objective planes or as a rotatable 3D
scatter. Play advances the generation automatically and loops at the end.

Axes are pinned across a cell's whole run, so playing it shows the population
moving rather than the axes rescaling around it. The limits are quantile-clipped
and always contain the front: a scattered initial population can sit several
times further out than anything that follows, and letting those few points set
the scale would squeeze everything worth seeing into a corner. Some early points
therefore fall outside the view. Zooming survives the next frame.

It reads only persisted artifacts, never runs anything, and tolerates a partial
sweep, so it can be pointed at a run still in progress. The tree is read once at
startup; restart it to pick up new cells.

The analytic front is overlaid only on runs the stand-in engine did not produce.
A placeholder run optimizes a different function, so drawing the front beside it
would invite a comparison that means nothing; the panel title says when the
overlay has been withheld.

`brbwarm.dashboard.data` carries no Dash or Plotly dependency and can be used on
its own from a notebook to load runs, metrics, and per-generation objective
vectors.
