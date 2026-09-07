"""Seed a population by walking the directions the rule base holds.

Structural knowledge is a direction to walk, not a filter to apply. From a
random start, move against the violation direction until feasible, then along
a random weighting of the objectives' directions until the boundary is
reached. Where to stop is decided by a feasibility test that may be the true
constraint function or the rule base's own prediction; the second costs no
evaluations before the search begins.

Directions are read from the rule base either once for the whole box, or
afresh at every point a walk sets out from, so that a rule about one corner
steers the walks that pass through it.
"""

from collections.abc import Callable
from itertools import combinations

import numpy as np

from brbwarm.prior.directional import RuleBase, derived_directions, local_directions

Feasibility = Callable[[np.ndarray], np.ndarray]
Directions = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]

# How the walk reads its directions: once over the box, or at every start.
READERS = ("global", "local")

# How the walk weighs the objectives' directions against each other: a fresh
# random draw per member, or a fixed spread over the simplex of trade-offs.
WEIGHTS = ("random", "lattice")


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
    while len(people) < count and people:
        people.append(people[generator.integers(len(people))])
    return np.array(people) if people else np.empty((0, n))


def structure_population(
    sign: np.ndarray,
    pull: np.ndarray,
    feasibility: Feasibility,
    count: int,
    seed: int,
    *,
    steps: int = 120,
    attempts: int = 12,
    tolerance: float = 1e-9,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """Return *count* designs walked to the boundary along one fixed direction table.

    Args:
        sign: Direction per variable and output; the last output is violation.
        pull: Share of each output's movement per variable.
        feasibility: Zero where feasible, positive where not.
        count: Population size.
        seed: Seed for starts and weightings.
        steps: Points evaluated along each line.
        attempts: Starts tried per individual before giving up.
        tolerance: Violation below which a design counts as feasible.
        weights: Optional weightings over the objectives, as for `walk_population`.

    Returns:
        Array of shape ``(n_found, n)``, padded by repetition up to *count*
        when some starts failed, or empty if none succeeded.
    """
    sign = np.asarray(sign, dtype=float)
    pull = np.asarray(pull, dtype=float)
    return walk_population(
        lambda _: (sign, pull),
        sign.shape[0],
        feasibility,
        count,
        seed,
        steps=steps,
        attempts=attempts,
        tolerance=tolerance,
        weights=weights,
    )


def warm_start(
    rule_base: RuleBase,
    count: int,
    seed: int,
    *,
    feasibility: Feasibility | None = None,
    reader: str = "local",
    delta: float = 0.15,
    weights: str = "lattice",
    steps: int = 120,
) -> np.ndarray:
    """Return an initial population read off the rule base.

    Direction comes from differentiating the rule base's own predictions,
    either once over the whole box or around each point a walk sets out from.
    Feasibility comes from its predicted violation unless a true constraint
    function is given, in which case the walk spends evaluations and the
    caller should count them.

    Args:
        rule_base: The engineer's knowledge, as rules.
        count: Population size.
        seed: Seed for the derivation and the walk.
        feasibility: Optional true constraint function, zero where feasible.
        reader: ``"global"`` reads one direction table for the box;
            ``"local"`` reads one at every start and seat.
        delta: Half-width of the local reading, per variable.
        weights: ``"lattice"`` spreads the members evenly over every
            trade-off; ``"random"`` draws a weighting per member instead,
            which is the ablation saying what the even spread is worth.
        steps: Points evaluated along each line.

    Returns:
        Array of shape ``(count, n)`` on the unit cube.

    Raises:
        ValueError: If *reader* or *weights* is not a known option.
    """
    if reader not in READERS:
        raise ValueError(f"reader must be one of {READERS}, got {reader!r}.")
    if weights not in WEIGHTS:
        raise ValueError(f"weights must be one of {WEIGHTS}, got {weights!r}.")
    test = feasibility if feasibility is not None else rule_base.stop()
    schedule = simplex_lattice(rule_base.n_outputs - 1, count) if weights == "lattice" else None
    if reader == "global":
        sign, pull = derived_directions(rule_base, seed)
        return structure_population(sign, pull, test, count, seed, steps=steps, weights=schedule)
    return walk_population(
        lambda design: local_directions(rule_base, design, delta=delta),
        rule_base.n_variables,
        test,
        count,
        seed,
        steps=steps,
        weights=schedule,
    )
