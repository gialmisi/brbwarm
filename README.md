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
| `src/brbwarm/problem/` | A tunable three-objective family with an analytically known front, and the boxed engineering problems with stored reference fronts. |
| `src/brbwarm/prior/` | The simulated engineer, the interview that turns a design history into coarse answers, the belief rule base built from those answers alone, and the walk that reads an initial population off the rule base. |
| `src/brbwarm/glue/` | The only place plain numpy arrays become DESDEO `Problem` and population objects. |
| `src/brbwarm/harness/` | Seed derivation, artifact IO, and the command line the workflow invokes. |
| `src/brbwarm/metrics/` | Convergence indicators against the reference front, per generation, and the set coverage between two runs. |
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
```

A configuration passed with `--configfile` is merged over the one the workflow
declares, and the merged result is written to `<results_dir>/resolved_config.yaml`
and handed to every job. So that file, not the one on the command line, records
what a sweep actually ran with.

## Arms

Every arm differs from the others only in its initial population, built by
`brbwarm.prior.arms.initial_population`:

| Arm | Initial population |
|---|---|
| `cold` | A Latin hypercube over the unit cube. |
| `directional` | A simulated engineer reads which way each variable pushes each output off their own design history; those directions become a belief rule base, and the population is walked off the rule base's predictions to where it expects the constraint boundary. |
| `interview` | The engineer answers a structured interview about past attempts, in words, bands and counts; the rule base is built from the answers alone and walked the same way. |
| `bluffing` | The same interview answered at random: as many statements, in the same places, about nothing. The control for the form of the knowledge. |

The engineer's history is drawn from the problem without reference to any
optimum or front, and nothing from any optimisation run reaches a rule base.
The `engineer` block of the configuration sets how long the history is, how
many surprises and worst designs the interview asks for, which ballpark form is
used, and whether the walk reads its directions globally or locally.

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
