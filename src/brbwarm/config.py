"""The settings of a sweep, read from a file rather than written into the code.

Every numerical setting of the study, the problems, the optimizers, the
population sizes, the evaluation budget, the seeds, the arms and the
engineer's interview, is an input here. The code holds no experiment
constants of its own.
"""

from pathlib import Path
from typing import Any, Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator


class EMOConfig(BaseModel):
    """Settings of one optimizer run, identical across arms by the fairness invariant."""

    model_config = ConfigDict(extra="allow")

    population_size: int = Field(default=100, gt=0)
    """Population size the optimizer runs at."""


class EngineerConfig(BaseModel):
    """How the simulated engineer is made and interviewed, identical across the warm arms.

    Attributes:
        history: How many past attempts the engineer remembers.
        surprises: How many two-condition statements the interview asks for at most.
        worst: How many of their worst designs the engineer names.
        ballpark: Whether the ballpark question asks one band per output
            (``centre``) or one per variable and level (``levels``).
        delta: Half-width of the walk's local reading of directions, per variable.
        weights: Whether the walk spreads the members over a lattice of
            trade-offs (``lattice``) or weighs the objectives at random per
            member (``random``).
        hedge: Share of a warm population drawn cold instead of walked.
    """

    history: int = Field(default=100, gt=0)
    surprises: int = Field(default=5, ge=0)
    worst: int = Field(default=0, ge=0)
    ballpark: Literal["centre", "levels"] = "centre"
    delta: float = Field(default=0.15, gt=0.0, le=1.0)
    weights: Literal["lattice", "random"] = "lattice"
    hedge: float = Field(default=0.0, ge=0.0, lt=1.0)


class SweepConfig(BaseModel):
    """A sweep: which problems, optimizers, populations, budget, seeds and arms.

    Attributes:
        problems: Registered problem names to run.
        algorithms: DESDEO optimizer names, such as ``nsga3``, ``nsga2`` or ``ibea``.
        populations: Population sizes asked for. Each is resolved per problem
            to the size the reference-vector lattice realises, and every
            optimizer runs at that size, so equal generations are equal
            evaluations.
        evaluations: Evaluation budget per run, the initial population included.
        seeds: Repetition seeds.
        arms: Arms to run; see `brbwarm.prior.arms.ARMS`.
        engineer: The simulated engineer behind the warm arms.
        hypervolume_reference: Every component of the hypervolume reference
            point, on the normalised scale where the front spans zero to one.
        base_seed: Added to every derived seed, so a whole sweep can be
            repeated under a different random stream.
        population_seed_offset: Offset of the seed the arms draw their
            populations from, per repetition.
        run_seed_offset: Offset of the seed the optimizer runs with, per
            repetition. Kept apart from the population seed so that the arms
            of one repetition share the optimizer's stream and differ only in
            their initial population.
    """

    model_config = ConfigDict(extra="forbid")

    problems: list[str] = Field(min_length=1)
    algorithms: list[str] = Field(min_length=1)
    populations: list[int] = Field(min_length=1)
    evaluations: int = Field(gt=0)
    seeds: list[int] = Field(min_length=1)
    arms: list[str] = Field(min_length=1)
    engineer: EngineerConfig = Field(default_factory=EngineerConfig)
    hypervolume_reference: float = Field(default=1.1, ge=1.0)
    base_seed: int = 0
    population_seed_offset: int = 500_000
    run_seed_offset: int = 530_000

    @field_validator("problems", "algorithms", "populations", "seeds", "arms")
    @classmethod
    def _unique(cls, value: list[Any]) -> list[Any]:
        if len(set(value)) != len(value):
            raise ValueError("Entries must be unique.")
        return value

    @field_validator("populations")
    @classmethod
    def _positive(cls, value: list[int]) -> list[int]:
        if any(size <= 0 for size in value):
            raise ValueError("Every population size must be positive.")
        return value

    @classmethod
    def from_yaml(cls, path: str | Path) -> Self:
        """Load a sweep configuration from a YAML file.

        Args:
            path: Path to the YAML file.

        Returns:
            The parsed configuration.
        """
        with Path(path).open(encoding="utf-8") as handle:
            return cls.model_validate(yaml.safe_load(handle))
