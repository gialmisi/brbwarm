"""Configuration schema for the experiments.

Every numerical setting of the study:``n``, ``K``, ``lambda``, ``epsilon``,
population size, budget, is a derived input instead of being hardcoded. This
module defines the schema of these settings, where they are read from, and the
cell identifier used as a Snakemake wildcard.
"""

import itertools
from pathlib import Path
from typing import Any, Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# Separator between ``key-value`` pairs inside a cell identifier.
_PAIR_SEP = "_"
# Separator between a factor name and its value inside a cell identifier.
_KV_SEP = "-"
# Field order used when building and parsing a cell identifier. Module-level
# rather than a class attribute: pydantic claims leading-underscore names.
_ID_FIELDS = (
    "n",
    "k",
    "lam",
    "epsilon",
    "quality",
    "regions",
    "addressed",
    "population",
    "budget",
)


class FactorCell(BaseModel):
    """One point of the factor grid.

    A cell fixes the problem difficulty, how much of the decision space the
    prior speaks about, and the budget horizon. It says nothing about the arm or the seed: those are
    separate wildcards, so the same cell is shared by every arm and repetition.

    Attributes:
        n: Number of decision variables.
        k: Number of jointly-constrained key variables.
        lam: Weight of the coupling term ``D(x)``. Serialised as ``lambda``.
        epsilon: Weight of the filler term ``Q(x)``.
        quality: Prior quality, the intended overlap with the oracle's efficient
            cells, in ``[0, 1]``.
        regions: How many regions the prior describes, from one up. A count of
            rules: how many parts of the design space a domain expert is able
            to say something about at all.
        addressed: How many key variables each rule comments on, from one up
            to *k*. A count rather than a fraction: the quantity of interest is
            how many variables a domain expert can say something about, and
            that is usually a small number.
        population: Population size the optimizer runs at. A factor rather
            than a setting: how weak the search is decides whether a better
            starting population still matters at the horizon, and a practitioner
            with an expensive simulator runs a small one.
        budget: Budget horizon in generations.
    """

    model_config = ConfigDict(populate_by_name=True, frozen=True)

    n: int = Field(gt=0)
    k: int = Field(gt=0)
    lam: float = Field(ge=0.0, alias="lambda")
    epsilon: float = Field(ge=0.0)
    quality: float = Field(ge=0.0, le=1.0)
    regions: int = Field(ge=1)
    addressed: int = Field(ge=1)
    population: int = Field(gt=0)
    budget: int = Field(gt=0)

    @model_validator(mode="after")
    def _validate(self) -> Self:
        if self.addressed > self.k:
            raise ValueError(
                f"addressed must not exceed k, got addressed={self.addressed} and k={self.k}."
            )
        # Naming `addressed` variables in three bands admits at most
        # 3 ** addressed distinct antecedents, so more rules than that cannot
        # be distinct however the cells fall. A problem may admit fewer still,
        # which only the generator can know; this catches what is impossible in
        # principle, so a sweep fails when it is configured rather than part
        # way through running.
        admissible = 3**self.addressed
        if self.regions > admissible:
            raise ValueError(
                f"regions must not exceed 3 ** addressed, since naming "
                f"{self.addressed} variables admits at most {admissible} distinct "
                f"antecedents; got regions={self.regions}."
            )
        return self

    @property
    def cell_id(self) -> str:
        """Return the filesystem-safe, round-trippable identifier of this cell.

        Example:
        ``n-5_k-3_lam-0.1_epsilon-0.01_quality-1.0_regions-5_addressed-3_budget-100``.
        """
        parts = [f"{name}{_KV_SEP}{getattr(self, name)!s}" for name in _ID_FIELDS]
        return _PAIR_SEP.join(parts)

    @classmethod
    def from_cell_id(cls, cell_id: str) -> Self:
        """Reconstruct a cell from its identifier.

        Args:
            cell_id: An identifier previously produced by :attr:`cell_id`.

        Returns:
            The reconstructed cell.

        Raises:
            ValueError: If *cell_id* is malformed or names unknown factors.
        """
        values: dict[str, Any] = {}
        for part in cell_id.split(_PAIR_SEP):
            name, sep, raw = part.partition(_KV_SEP)
            if not sep:
                raise ValueError(f"Malformed cell id segment {part!r} in {cell_id!r}.")
            values[name] = raw
        if set(values) != set(_ID_FIELDS):
            missing = set(_ID_FIELDS) - set(values)
            extra = set(values) - set(_ID_FIELDS)
            raise ValueError(
                f"Cell id {cell_id!r} has missing={sorted(missing)} extra={sorted(extra)}."
            )
        return cls.model_validate(values)

    def __str__(self) -> str:
        """Return the cell identifier."""
        return self.cell_id


class FactorGrid(BaseModel):
    """The swept values of every factor, expanded to a full Cartesian grid."""

    model_config = ConfigDict(populate_by_name=True)

    n: list[int]
    k: list[int]
    lam: list[float] = Field(alias="lambda")
    epsilon: list[float]
    quality: list[float]
    regions: list[int]
    addressed: list[int]
    population: list[int]
    budget: list[int]

    @field_validator(
        "n", "k", "lam", "epsilon", "quality", "regions", "addressed", "population", "budget"
    )
    @classmethod
    def _non_empty(cls, value: list[Any]) -> list[Any]:
        if not value:
            raise ValueError("Every factor must list at least one value.")
        return value

    def cells(self) -> list[FactorCell]:
        """Expand the grid into every factor cell, in a deterministic order."""
        names = (
            "n",
            "k",
            "lam",
            "epsilon",
            "quality",
            "regions",
            "addressed",
            "population",
            "budget",
        )
        return [
            FactorCell(**dict(zip(names, combo, strict=True)))
            for combo in itertools.product(*(getattr(self, name) for name in names))
        ]


class EMOConfig(BaseModel):
    """Settings of the EMO run, identical across arms by the fairness invariant."""

    model_config = ConfigDict(extra="allow")

    engine: Literal["placeholder", "desdeo"] = "desdeo"
    """Which implementation runs a cell. ``desdeo`` is the real optimizer;
    ``placeholder`` substitutes stand-ins for the problem, the search, and the
    metric, and exists only to exercise the workflow itself."""

    population_size: int = Field(default=100, gt=0)
    """Population size used where no factor cell supplies one, such as building
    a reference front. A sweep takes the size from the cell instead, since it is
    a factor there rather than a setting."""


class EngineerConfig(BaseModel):
    """How the simulated engineer is made and interviewed, identical across the warm arms.

    Attributes:
        history: How many past attempts the engineer remembers.
        surprises: How many two-condition statements the interview asks for at most.
        worst: How many of their worst designs the engineer names.
        ballpark: Whether the ballpark question asks one band per output
            (``centre``) or one per variable and level (``levels``).
        reader: Whether the walk reads directions once over the box
            (``global``) or afresh where each walk stands (``local``).
        delta: Half-width of a local reading, per variable.
        weights: Whether the walk spreads the members over a lattice of
            trade-offs (``lattice``) or weighs the objectives at random per
            member (``random``).
    """

    history: int = Field(default=100, gt=0)
    surprises: int = Field(default=5, ge=0)
    worst: int = Field(default=0, ge=0)
    ballpark: Literal["centre", "levels"] = "centre"
    reader: Literal["global", "local"] = "local"
    delta: float = Field(default=0.15, gt=0.0, le=1.0)
    weights: Literal["lattice", "random"] = "lattice"


class ExperimentConfig(BaseModel):
    """Top-level configuration: the arms, the factor grid, the seeds, the EMO."""

    model_config = ConfigDict(populate_by_name=True)

    arms: list[str] = Field(min_length=1)
    seeds: list[int] = Field(min_length=1)

    problems: list[str] = Field(default=["needle"], min_length=1)
    """Problems to run against. Part of the artifact path, so results for
    different problems coexist rather than overwrite one another."""

    algorithms: list[str] = Field(default=["nsga3"], min_length=1)
    """Optimizers to run. Also part of the artifact path, for the same reason:
    two algorithms over one grid are two sets of results, not one."""

    factors: FactorGrid
    """The grid every problem shares, unless it says otherwise below."""

    problem_factors: dict[str, dict[str, list[Any]]] = Field(default_factory=dict)
    """Factors a named problem replaces in the shared grid.

    A real problem fixes its own dimension, so ``n`` cannot be a difficulty knob
    for it the way it is for the needle, and ``k`` is bounded by it. Only the
    factors a problem names are replaced; the rest of the grid, which is where
    the arms, the budget and the axes of partiality live, stays shared so that
    results remain comparable across problems.
    """

    emo: EMOConfig = Field(default_factory=EMOConfig)
    engineer: EngineerConfig = Field(default_factory=EngineerConfig)
    """The simulated engineer behind every warm arm."""
    reference_front_points: int = Field(default=500, gt=0)
    """How many points to place along the analytic front when using it as the
    IGD reference set."""

    hypervolume_reference: float = Field(default=1.1, ge=1.0)
    """Every component of the hypervolume reference point."""

    base_seed: int = 0
    """Root of the seed derivation tree; see :func:`brbwarm.harness.seeds.derive_seed`."""

    @model_validator(mode="after")
    def _known_problems_only(self) -> Self:
        unknown = set(self.problem_factors) - set(self.problems)
        if unknown:
            raise ValueError(
                f"problem_factors names {sorted(unknown)}, which are not being run. "
                f"Problems swept here: {sorted(self.problems)}."
            )
        # Applying each override now turns a bad grid into an error at load
        # rather than part way through a sweep.
        for problem in self.problems:
            self.grid_for(problem)
        return self

    @field_validator("arms", "seeds", "problems", "algorithms")
    @classmethod
    def _unique(cls, value: list[Any]) -> list[Any]:
        if len(set(value)) != len(value):
            raise ValueError("Entries must be unique.")
        return value

    @classmethod
    def from_yaml(cls, path: str | Path) -> Self:
        """Load a configuration from a YAML file.

        Args:
            path: Path to the YAML file.

        Returns:
            The parsed configuration.
        """
        with Path(path).open(encoding="utf-8") as handle:
            return cls.model_validate(yaml.safe_load(handle))

    def grid_for(self, problem: str | None = None) -> FactorGrid:
        """Return the grid a problem is swept over.

        Args:
            problem: The problem's registered name, or ``None`` for the shared
                grid as written.

        Returns:
            The shared grid with that problem's overrides applied.
        """
        overrides = self.problem_factors.get(problem or "", {})
        if not overrides:
            return self.factors
        return FactorGrid.model_validate({**self.factors.model_dump(by_alias=True), **overrides})

    def cells(self, problem: str | None = None) -> list[FactorCell]:
        """Return every factor cell a problem is swept over.

        Args:
            problem: The problem's registered name, or ``None`` for the shared
                grid as written.

        Returns:
            The cells, in grid order.
        """
        return self.grid_for(problem).cells()

    def cell_ids(self, problem: str | None = None) -> list[str]:
        """Return the identifier of every factor cell a problem is swept over.

        Args:
            problem: The problem's registered name, or ``None`` for the shared
                grid as written.

        Returns:
            The identifiers, in grid order.
        """
        return [cell.cell_id for cell in self.cells(problem)]

    def all_cell_ids(self) -> list[str]:
        """Return every identifier any problem is swept over, deduplicated.

        Used where the workflow needs one pattern covering the whole run, such
        as the wildcard constraint on the cell component of a path.

        Returns:
            The identifiers, in first-seen order.
        """
        seen: dict[str, None] = {}
        for problem in self.problems:
            for cell_id in self.cell_ids(problem):
                seen.setdefault(cell_id, None)
        return list(seen)
