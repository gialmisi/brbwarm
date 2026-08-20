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
├── xlemoo-brb/     # this repo — depends on both libraries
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
