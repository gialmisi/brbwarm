"""Design histories an engineer could actually have.

The directional prior is built from what a person learned by building things,
never from the Pareto front. These generators stand in for that past. One is a
spread of feasible designs, the better half of what was tried. The other is the
narrow history of iterating on an existing product. Both are drawn without any
reference to the optimum, so an engineer simulated from them describes the
problem from experience rather than from the answer.
"""

import numpy as np

from brbwarm.problem.boxed import BoxedProblem


def design_history(
    family: BoxedProblem,
    count: int,
    seed: int,
    *,
    keep_share: float = 0.5,
    failed_share: float = 0.3,
    batch: int = 5000,
    limit: int = 200_000,
) -> np.ndarray:
    """Return designs a person might remember: the better half of what worked, and some that did not.

    Uniform draws are kept if feasible until ``count / keep_share`` of them
    exist; those are the attempts. They are ranked by one random weighting of
    the objectives and the best *keep_share* of them retained, so at the
    default the history is the better half of what worked. A *failed_share* of the
    history is then raw attempts, drawn uniformly whether or not they were
    feasible. That part is not optional. An engineer learns where a constraint
    bites from the designs that broke it, and a history with no failures in it
    makes constraint violation a constant nobody can read a direction from. No
    point on the front is involved anywhere.

    Args:
        family: The problem, on the unit cube.
        count: How many designs to return at most.
        seed: Seed for the draws and the weighting.
        keep_share: Fraction of feasible draws retained, from the better end.
        failed_share: Fraction of the history that is raw attempts.
        batch: Draws per evaluation call.
        limit: Cap on total draws, so a problem with a tiny feasible region
            returns what it found rather than looping.

    Returns:
        Array of shape ``(n_designs, n)``, possibly fewer than *count*.
    """
    generator = np.random.default_rng(seed)
    attempts = int(round(count * failed_share))
    raw = generator.random((attempts, family.n))
    # Drawn before the batches, so the batch size, a computational setting,
    # cannot change which weighting the engineer's memory is ranked by.
    weights = np.asarray(generator.random(family.n_objectives), dtype=float)
    weights /= weights.sum()
    count = count - attempts
    # How many feasible attempts the engineer made before keeping the better
    # part of them. Drawn in full whatever the share kept, or a smaller share
    # would silently shorten the history.
    wanted = int(round(count / max(keep_share, 1e-9)))
    kept: list[np.ndarray] = []
    drawn = 0
    while sum(len(k) for k in kept) < wanted and drawn < limit:
        x = generator.random((batch, family.n))
        drawn += batch
        kept.append(x[np.asarray(family.violations(x)) <= 0.0])
    feasible = np.vstack(kept) if kept else np.empty((0, family.n))
    if len(feasible) < 4:
        return np.vstack([feasible, raw])
    # Only the first draws are the engineer's attempts. A batch finds far more
    # feasible designs than are wanted, and ranking them all would keep the
    # elite of thousands rather than the better part of a modest history.
    tried = feasible[:wanted]
    objectives = np.asarray(family.evaluate(tried))
    merit = objectives @ weights
    best = np.argsort(merit)[: max(int(len(tried) * keep_share), 2)]
    return np.vstack([tried[best][:count], raw])


def clustered_history(
    family: BoxedProblem,
    anchor: np.ndarray,
    spread: float,
    count: int,
    seed: int,
    *,
    failed_share: float = 0.3,
    tries: int = 200,
) -> np.ndarray:
    """Return iterations around one existing design, with the ones that failed.

    Real design histories cluster: a team changes an existing product a little
    at a time. Perturbing one anchor gives that kind of past. A *failed_share*
    of what is returned is iterations that broke a constraint, because a
    history with no failures makes violation a constant nobody can read a
    direction from, and a team remembers what broke as well as what worked.

    Args:
        family: The problem, on the unit cube.
        anchor: The existing design, shape ``(n,)``.
        spread: Standard deviation of the perturbation, per variable.
        count: How many designs to return at most.
        seed: Seed for the perturbations.
        failed_share: Share of the history that is failed iterations.
        tries: Cap on perturbation rounds.

    Returns:
        Array of shape ``(n_designs, n)``, feasible iterations first, possibly
        fewer than *count* when the neighbourhood does not supply enough.
    """
    generator = np.random.default_rng(seed)
    anchor = np.asarray(anchor, dtype=float)
    want_failed = int(round(count * failed_share))
    want_ok = count - want_failed
    ok: list[np.ndarray] = []
    failed: list[np.ndarray] = []
    for _ in range(tries):
        if sum(len(k) for k in ok) >= want_ok and sum(len(k) for k in failed) >= want_failed:
            break
        x = np.clip(anchor + generator.normal(0.0, spread, (count, family.n)), 0.0, 1.0)
        broken = np.asarray(family.violations(x)) > 0.0
        ok.append(x[~broken])
        failed.append(x[broken])
    good = (np.vstack(ok) if ok else np.empty((0, family.n)))[:want_ok]
    bad = (np.vstack(failed) if failed else np.empty((0, family.n)))[:want_failed]
    return np.vstack([good, bad])
