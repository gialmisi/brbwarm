"""The pieces the rule base is built and read with.

Rank correlation reads the engineer's directions off a design history,
memberships turn a design into activation weights over the levels of a
variable, and the evidential reasoning rule, as implemented in desdeo-brb,
combines the activated rules into one belief distribution per output.
"""

import numpy as np
from scipy.stats import rankdata


def spearman_columns(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Return the rank correlation of every column of *x* with every column of *y*.

    Ties take their average rank. A constant column has no spread and
    correlates with nothing, rather than acquiring a spurious trend from
    storage order.

    Args:
        x: Array of shape ``(n, p)``.
        y: Array of shape ``(n, q)``.

    Returns:
        Array of shape ``(p, q)``.
    """

    def standardised(a: np.ndarray) -> np.ndarray:
        ranks = rankdata(a, axis=0).astype(float)
        spread = ranks.std(axis=0)
        centred = ranks - ranks.mean(axis=0)
        return np.divide(centred, spread, out=np.zeros_like(centred), where=spread > 1e-12)

    return (
        standardised(np.asarray(x, dtype=float)).T
        @ standardised(np.asarray(y, dtype=float))
        / len(x)
    )


def memberships(values: np.ndarray, points: np.ndarray, spread: float) -> np.ndarray:
    """Return how much each value belongs to each referential point, rows summing to one.

    Args:
        values: One variable's values, shape ``(n,)``.
        points: The referential points of that variable, evenly spaced.
        spread: Width of a point's membership as a share of the spacing.

    Returns:
        Array of shape ``(n, len(points))``.
    """
    sigma = max(spread * float(np.mean(np.diff(points))), 1e-6) if len(points) > 1 else 1.0
    raw = np.exp(-0.5 * ((values[:, None] - points[None, :]) / sigma) ** 2)
    totals = raw.sum(axis=1, keepdims=True)
    return np.divide(raw, totals, out=np.zeros_like(raw), where=totals > 0)


def evidential(weights: np.ndarray, beliefs: np.ndarray) -> np.ndarray:
    """Combine rules with the analytic evidential reasoning algorithm of desdeo-brb.

    Args:
        weights: Normalised activation of every rule on every design, shape
            ``(designs, rules)``.
        beliefs: Belief of every rule over the grades of one output, shape
            ``(rules, grades)``, rows summing to at most one; the remainder is
            the rule's ignorance.

    Returns:
        Combined belief per design, shape ``(designs, grades)``, clipped to the
        unit interval against round off. A design that activates no rule gets
        no belief.
    """
    from desdeo_brb.inference import compute_combined_belief_degrees

    weights = np.asarray(weights, dtype=float)
    beliefs = np.asarray(beliefs, dtype=float)
    combined = np.zeros((len(weights), beliefs.shape[1]))
    active = weights.sum(axis=1) > 0
    if active.any():
        combined[active] = compute_combined_belief_degrees(beliefs, weights[active])
    return np.clip(combined, 0.0, 1.0)
