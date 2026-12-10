"""Seed a population by walking the directions the rule base holds.

Structural knowledge is a direction to walk, not a filter to apply. From a
random start, move against the predicted violation until the rule base
expects a feasible design, then along a weighting of the objectives'
directions until the predicted boundary is reached. Where to stop is decided
by a feasibility test that is the rule base's own prediction unless a true
constraint function is given, so no evaluation is spent before the search
begins.

Directions are read from the rule base afresh at every point a walk sets out
from, by finite differences of its own predictions, so a rule about one
corner steers the walks that pass through it. The weightings are spread
evenly over the trade-offs, so the population prefers none of them.
"""

from collections.abc import Callable
from itertools import combinations
from typing import Protocol

import numpy as np

Feasibility = Callable[[np.ndarray], np.ndarray]
Directions = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]

# How the walk weighs the objectives' directions against each other: a fixed
# spread over the simplex of trade-offs, or a fresh random draw per member.
WEIGHTS = ("lattice", "random")


class RuleBase(Protocol):
    """What the walk needs of a rule base: a shape, a prediction, and a stop."""

    n_variables: int
    n_outputs: int

    def predict(self, designs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the expected position of each output and the ignorance about it."""
        ...

    def stop(self, threshold: float = 0.5) -> Feasibility:
        """Return a feasibility test read off the predicted violation."""
        ...


def local_directions(
    rule_base: RuleBase, design: np.ndarray, *, delta: float = 0.15
) -> tuple[np.ndarray, np.ndarray]:
    """Return which way each variable pushes each output around one design.

    Finite differences of the rule base's own predictions, one variable at a
    time, taken at the design rather than averaged over the box. Nothing here
    reads anything but the rule base.

    Args:
        rule_base: The rule base to differentiate.
        design: Where to read, shape ``(n_variables,)`` on the unit cube.
        delta: Half-width of the difference per variable, clipped to the cube.

    Returns:
        Sign and pull, each of shape ``(n_variables, n_outputs)``: the
        direction of each effect, and each variable's share of an output's
        movement.
    """
    design = np.asarray(design, dtype=float)
    n = rule_base.n_variables
    lower, upper = np.tile(design, (n, 1)), np.tile(design, (n, 1))
    lower[np.arange(n), np.arange(n)] = np.clip(design - delta, 0.0, 1.0)
    upper[np.arange(n), np.arange(n)] = np.clip(design + delta, 0.0, 1.0)
    change = rule_base.predict(upper)[0] - rule_base.predict(lower)[0]
    sign = np.sign(np.where(np.abs(change) > 1e-6, change, 0.0))
    magnitude = np.abs(change)
    totals = magnitude.sum(axis=0, keepdims=True)
    return sign, np.divide(magnitude, totals, out=np.zeros_like(magnitude), where=totals > 0)


def simplex_lattice(n_objectives: int, count: int) -> np.ndarray:
    """Return *count* weightings spread evenly over the simplex, corners first.

    The Das and Dennis lattice at the finest resolution that holds *count*
    points, thinned evenly to *count* with every corner kept. A population
    walked with these covers every trade-off alike and prefers none, which is
    what a warm start built from preference-free answers should do.

    Args:
        n_objectives: Number of objectives the weightings are over.
        count: How many weightings to return.

    Returns:
        Array of shape ``(count, n_objectives)`` with rows summing to one.

    Raises:
        ValueError: If there is no objective or no weighting to return.
    """
    if n_objectives < 1 or count < 1:
        raise ValueError("simplex_lattice needs at least one objective and one weighting.")
    if n_objectives == 1:
        return np.ones((count, 1))
    resolution = 1
    while len(list(combinations(range(resolution + n_objectives - 1), n_objectives - 1))) < count:
        resolution += 1
    points = []
    for cuts in combinations(range(resolution + n_objectives - 1), n_objectives - 1):
        parts = np.diff((-1, *cuts, resolution + n_objectives - 1)) - 1
        points.append(parts / resolution)
    lattice = np.array(points, dtype=float)
    corner = np.flatnonzero(lattice.max(axis=1) == 1.0)
    inner = np.flatnonzero(lattice.max(axis=1) < 1.0)
    wanted = max(count - len(corner), 0)
    step = max(len(inner) // wanted, 1) if wanted else 1
    order = list(corner) + list(inner[::step])[:wanted]
    chosen = lattice[order]
    if len(chosen) < count:
        filler = np.setdiff1d(np.arange(len(lattice)), order)[: count - len(chosen)]
        chosen = np.vstack([chosen, lattice[filler]])
    return chosen[:count]


def line_search(
    start: np.ndarray,
    direction: np.ndarray,
    feasibility: Feasibility,
    *,
    steps: int,
    want_feasible: bool,
    tolerance: float = 1e-9,
) -> np.ndarray | None:
    """Slide along a direction and return the point wanted, or ``None``.

    With *want_feasible*, return the first feasible point on the line. Otherwise
    return the last feasible point before the boundary is crossed.
    """
    if not np.any(np.abs(direction) > 1e-12):
        return None
    line = np.clip(
        start[None, :] + np.linspace(0.0, 1.0, steps)[:, None] * direction[None, :], 0.0, 1.0
    )
    broken = np.asarray(feasibility(line)) > tolerance
    if want_feasible:
        good = np.flatnonzero(~broken)
        return line[good[0]] if len(good) else None
    if broken[0]:
        return None
    first = np.flatnonzero(broken)
    return line[first[0] - 1] if len(first) else line[-1]


def walk_population(
    directions: Directions,
    n: int,
    feasibility: Feasibility,
    count: int,
    seed: int,
    *,
    steps: int = 120,
    attempts: int = 12,
    tolerance: float = 1e-9,
    weights: np.ndarray | None = None,
    trace: list[tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None,
) -> np.ndarray:
    """Return *count* designs walked to the boundary, reading directions where each walk stands.

    Args:
        directions: Sign and pull at a design; the last output is violation.
        n: Number of variables.
        feasibility: Zero where feasible, positive where not.
        count: Population size.
        seed: Seed for starts and weightings.
        steps: Points evaluated along each line.
        attempts: Starts tried per individual before giving up.
        tolerance: Violation below which a design counts as feasible.
        weights: Optional weightings over the objectives, shape
            ``(k, n_objectives)``, handed out in a seeded order and cycled;
            ``None`` draws a fresh random weighting per member.
        trace: Optional list to which each walked member's start, seat and
            landing point are appended, for illustration; it changes nothing
            in the walk.

    Returns:
        Array of shape ``(n_found, n)``, padded by repetition up to *count*
        when some starts failed, or empty if none succeeded.
    """
    generator = np.random.default_rng(seed)
    schedule = None
    if weights is not None:
        schedule = np.asarray(weights, dtype=float)
        schedule = schedule[generator.permutation(len(schedule))]
    people: list[np.ndarray] = []
    tries = 0
    while len(people) < count and tries < count * attempts:
        tries += 1
        start = np.asarray(generator.random(n), dtype=float)
        seat: np.ndarray | None = start
        if np.asarray(feasibility(start[None, :]))[0] > tolerance:
            sign, pull = directions(start)
            toward_feasible = -sign[:, -1] * pull[:, -1]
            if not np.any(np.abs(toward_feasible) > 1e-12):
                toward_feasible = -sign[:, -1]
            seat = line_search(
                start,
                toward_feasible,
                feasibility,
                steps=steps,
                want_feasible=True,
                tolerance=tolerance,
            )
        if seat is None:
            continue
        sign, pull = directions(seat)
        if schedule is None:
            weighting = np.asarray(generator.random(sign.shape[1] - 1), dtype=float)
            weighting /= weighting.sum()
        else:
            weighting = schedule[len(people) % len(schedule)]
        direction = -(sign[:, :-1] * pull[:, :-1] * weighting[None, :]).sum(axis=1)
        norm = np.linalg.norm(direction)
        if norm > 1e-12:
            direction = direction / norm
        landed = line_search(
            seat, direction, feasibility, steps=steps, want_feasible=False, tolerance=tolerance
        )
        people.append(landed if landed is not None else seat)
        if trace is not None:
            trace.append((start, seat, people[-1]))
    while len(people) < count and people:
        people.append(people[generator.integers(len(people))])
    return np.array(people) if people else np.empty((0, n))


def warm_start(
    rule_base: RuleBase,
    count: int,
    seed: int,
    *,
    feasibility: Feasibility | None = None,
    delta: float = 0.15,
    weights: str = "lattice",
    steps: int = 120,
    trace: list[tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None,
) -> np.ndarray:
    """Return an initial population read off the rule base.

    Direction comes from differentiating the rule base's own predictions
    around each point a walk sets out from. Feasibility comes from its
    predicted violation unless a true constraint function is given, in which
    case the walk spends evaluations and the caller should count them.

    Args:
        rule_base: The engineer's knowledge, as rules.
        count: Population size.
        seed: Seed for the walk.
        feasibility: Optional true constraint function, zero where feasible.
        delta: Half-width of the local reading, per variable.
        weights: ``"lattice"`` spreads the members evenly over every
            trade-off; ``"random"`` draws a weighting per member instead.
        steps: Points evaluated along each line.
        trace: Optional list for each member's start, seat and landing
            point; see `walk_population`.

    Returns:
        Array of shape ``(count, n)`` on the unit cube, or fewer rows when
        no walk found a seat, or none when none did.

    Raises:
        ValueError: If *weights* is not a known option.
    """
    if weights not in WEIGHTS:
        raise ValueError(f"weights must be one of {WEIGHTS}, got {weights!r}.")
    test = feasibility if feasibility is not None else rule_base.stop()
    schedule = simplex_lattice(rule_base.n_outputs - 1, count) if weights == "lattice" else None
    return walk_population(
        lambda design: local_directions(rule_base, design, delta=delta),
        rule_base.n_variables,
        test,
        count,
        seed,
        steps=steps,
        weights=schedule,
        trace=trace,
    )
