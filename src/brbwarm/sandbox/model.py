"""What the sandbox does, separated from how it is displayed.

A rule is edited as a row: one cell per key variable holding a referential value
or `SILENT`, one cell per objective holding the consequent, and a weight.
That grid is exactly the payload a decision maker supplies, and it round-trips
to a `brbwarm.prior.rules.RuleSet` without any interface code involved.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl

from brbwarm.prior.brb import BRBPrior
from brbwarm.prior.initialization import cold_latin_hypercube
from brbwarm.prior.rules import Referential, Rule, RuleSet
from brbwarm.problem.base import ReferentialProblem
from brbwarm.problem.family import N_OBJECTIVES
from brbwarm.problem.registry import family_for

# Marks a variable a rule says nothing about.
SILENT = "-"

# Choices offered for an antecedent cell.
ANTECEDENT_CHOICES = (SILENT, *(value.value for value in Referential))

# Choices offered for a consequent cell. An expert may comment on some
# objectives and not others  ("when x_1 is low, f_1 is low and f_2 is medium"
# says nothing about f_3) so silence is offered here too.
CONSEQUENT_CHOICES = (SILENT, *(value.value for value in Referential))

# Labels of the two populations the sandbox compares.
WARM = "warm (your rules)"
COLD = "cold (latin hypercube)"


@dataclass(frozen=True)
class Scenario:
    """The problem and run settings the sandbox is exploring.

    Attributes:
        n: Number of decision variables.
        k: Number of key variables.
        lam: Weight of the coupling term.
        epsilon: Weight of the filler term.
        population_size: Individuals in the initial population.
        budget: Generations to run when the optimizer is invoked.
        seed: Seed for sampling and for the run.
        problem: Which problem family to build.
        algorithm: Which optimizer to run.
    """

    n: int = 10
    k: int = 8
    lam: float = 8.0
    epsilon: float = 0.01
    population_size: int = 91
    budget: int = 100
    seed: int = 1
    problem: str = "needle"
    algorithm: str = "nsga3"

    def family(self) -> ReferentialProblem:
        """Return the problem family this scenario describes."""
        return family_for(self.problem, self)


def variable_names(family: ReferentialProblem) -> list[str]:
    """Return the column name for each key variable."""
    return [f"x_{index + 1}" for index in range(family.k)]


def objective_names() -> list[str]:
    """Return the column name for each objective consequent."""
    return [f"f_{index + 1}" for index in range(N_OBJECTIVES)]


def blank_rows(family: ReferentialProblem, count: int = 1) -> list[dict[str, Any]]:
    """Return editable rows saying nothing at all.

    Args:
        family: The problem the rules will refer to.
        count: How many rows to produce.

    Returns:
        Rows with every variable silent and every consequent at ``medium``.
    """
    return [
        {
            **dict.fromkeys(variable_names(family), SILENT),
            **dict.fromkeys(objective_names(), Referential.MEDIUM.value),
            "weight": 1.0,
        }
        for _ in range(count)
    ]


def oracle_rows(family: ReferentialProblem, addressed: int) -> list[dict[str, Any]]:
    """Return editable rows for the truly efficient regions.

    The "correct rules" offered as a starting point: one row per efficient cell,
    each commenting on the first *addressed* key variables and describing that
    region accurately.

    Args:
        family: The problem the rules refer to.
        addressed: How many key variables each rule comments on, from one to *k*.

    Returns:
        One row per efficient cell.

    Raises:
        ValueError: If *addressed* is outside ``[1, k]``.
    """
    if not 1 <= addressed <= family.k:
        raise ValueError(f"addressed must be in [1, {family.k}], got {addressed}.")

    names = variable_names(family)
    rows = []
    for cell in family.efficient_cells():
        row: dict[str, Any] = dict.fromkeys(names, SILENT)
        for index in range(addressed):
            row[names[index]] = cell[index].value
        for name, value in zip(objective_names(), family.cell_to_true_tuple(cell), strict=True):
            row[name] = value.value
        row["weight"] = 1.0
        rows.append(row)
    return rows


def rule_set_from_rows(rows: list[dict[str, Any]], family: ReferentialProblem) -> RuleSet:
    """Build a rule set from edited rows.

    Args:
        rows: One row per rule, as produced by :func:`blank_rows`.
        family: The problem the rules refer to.

    Returns:
        The rule set the rows describe.

    Raises:
        ValueError: If a row addresses no variable, if two rows share an
            antecedent, or if no row says anything.
    """
    names = variable_names(family)
    rules = []
    for position, row in enumerate(rows, start=1):
        antecedent = {
            index: Referential(row[name])
            for index, name in enumerate(names)
            if str(row.get(name, SILENT)) != SILENT
        }
        if not antecedent:
            raise ValueError(
                f"Rule {position} comments on no variable. Set at least one, or delete the row."
            )
        consequents: list[dict[Referential, float]] = [
            {} if str(row.get(name, SILENT)) == SILENT else {Referential(row[name]): 1.0}
            for name in objective_names()
        ]
        # An empty cell means "unweighted"; a zero is a mistake worth reporting,
        # so the two cases are separated rather than both falling back to one.
        raw = row.get("weight", 1.0)
        weight = 1.0 if raw is None or (isinstance(raw, float) and np.isnan(raw)) else float(raw)
        if weight <= 0:
            raise ValueError(f"Rule {position} has weight {weight}; weights must be positive.")
        rules.append(Rule(antecedent=antecedent, consequents=consequents, weight=weight))

    if not rules:
        raise ValueError("No rules given. Add at least one.")
    return RuleSet(
        n_variables=family.n,
        n_objectives=N_OBJECTIVES,
        rules=rules,
        provenance="sandbox:authored",
    )


def initial_populations(scenario: Scenario, rule_set: RuleSet) -> dict[str, np.ndarray]:
    """Build the populations to compare, one per arm.

    Args:
        scenario: The problem and run settings.
        rule_set: The authored prior.

    Returns:
        Mapping from arm label to decision vectors.
    """
    prior = BRBPrior.construct_from_rules(rule_set)
    return {
        WARM: prior.sample(scenario.population_size, seed=scenario.seed),
        COLD: cold_latin_hypercube(scenario.population_size, scenario.n, seed=scenario.seed),
    }


def population_diagnostics(
    family: ReferentialProblem, population: np.ndarray, front: np.ndarray
) -> dict[str, float]:
    """Describe where a population sits before anything has evolved.

    Args:
        family: The problem being solved.
        population: Decision vectors of shape ``(size, n)``.
        front: The analytic front.

    Returns:
        Distance to the front, how far the population sits from the efficient
        set, and how much of the front it spreads across.
    """
    from brbwarm.metrics.convergence import igd_at

    objectives = family.evaluate(population)
    return {
        "igd": igd_at(objectives, front),
        "distance": float(family.distance_to_efficient_set(population).mean()),
        "f1_extent": float(objectives[:, 0].max() - objectives[:, 0].min()),
    }


def run_arms(scenario: Scenario, populations: dict[str, np.ndarray]) -> dict[str, pl.DataFrame]:
    """Run the optimizer once per arm, from each supplied population.

    Args:
        scenario: The problem and run settings.
        populations: Mapping from arm label to its initial population.

    Returns:
        Mapping from arm label to that run's per-generation record.
    """
    from brbwarm.config import EMOConfig
    from brbwarm.glue.emo import run_emo
    from brbwarm.glue.problem_adapter import as_desdeo_problem

    family = scenario.family()
    problem = as_desdeo_problem(family)
    config = EMOConfig(engine="desdeo", population_size=scenario.population_size)
    records = {}
    for label, population in populations.items():
        record, _ = run_emo(
            problem,
            population,
            config,
            scenario.budget,
            scenario.seed,
            algorithm=scenario.algorithm,
        )
        records[label] = record
    return records


def igd_curves(
    family: ReferentialProblem, records: dict[str, pl.DataFrame], front: np.ndarray
) -> dict[str, list[float]]:
    """Return the IGD trajectory of each run.

    Args:
        family: The problem being solved.
        records: Mapping from arm label to run record.
        front: The analytic front.

    Returns:
        Mapping from arm label to IGD per generation.
    """
    from brbwarm.metrics.convergence import igd_trajectory

    return {
        label: [float(value) for value in igd_trajectory(record, front)]
        for label, record in records.items()
    }


def objectives_at(record: pl.DataFrame, generation: int | None = None) -> np.ndarray:
    """Return one generation's objective vectors from a run record.

    Args:
        record: A run record.
        generation: Which generation. Defaults to the last recorded.

    Returns:
        Objective vectors of shape ``(size, 3)``.
    """
    if generation is None:
        last = record["generation"].max()
        assert isinstance(last, int)  # noqa: S101 - a schema guarantee, not a check
        generation = last
    wanted = generation
    return record.filter(pl.col("generation") == wanted).select("f_1", "f_2", "f_3").to_numpy()
