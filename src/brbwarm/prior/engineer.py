"""An engineer who reads directions off the designs they have built.

What is asked of them is which way each variable pushes each output, how hard
in rough terms, and nothing where they have not noticed a relationship. That is
elicited here by rank correlation over a design history with measured
performance, which is a stand-in for a person who mostly knows the signs from
physics and the strengths from experience.

Knowledge of the Pareto front is never used. A bluffing engineer, who states
random directions with the same confidence, is the control that separates the
worth of the answers from the worth of having answered.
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


class DirectionalEngineer:
    """Directions and strengths read off a design history.

    Args:
        history: Designs this person has built, shape ``(n_designs, n)``, on
            the unit cube.
        measured: Their measured outputs, shape ``(n_designs, n_outputs)``,
            objectives followed by constraint violation.
        noticeable: Rank correlation below which no direction is claimed.
        buckets: Cutoffs turning strength into minor, moderate and major, as a
            pair of correlations; ``None`` keeps the exact value. People give
            three levels, not decimals.
        bluffing: Draw signs and strengths at random instead. The same number
            of claims in the same form, about nothing.
        seed: Seed for the bluffing draws.

    Attributes:
        sign: Direction per variable and output, in ``{-1, 0, 1}``.
        strength: How firmly each direction is held, in ``[0, 1]``.
        pull: Strength normalised over variables per output; how an output's
            movement divides between the variables that move it.
    """

    def __init__(
        self,
        history: np.ndarray,
        measured: np.ndarray,
        *,
        noticeable: float = 0.15,
        buckets: tuple[float, float] | None = None,
        bluffing: bool = False,
        seed: int = 0,
    ) -> None:
        """Read the directions off the history, or make them up when bluffing."""
        history = np.asarray(history, dtype=float)
        measured = np.asarray(measured, dtype=float)
        if len(history) != len(measured):
            raise ValueError("Every remembered design needs its measured outputs.")
        if len(history) < 3:
            raise ValueError("A history of fewer than three designs supports no direction.")
        n, width = history.shape[1], measured.shape[1]

        correlation = spearman_columns(history, measured)
        noticed = np.abs(correlation) >= noticeable
        if bluffing:
            # The same claims the honest engineer would make, with the
            # directions and strengths drawn at random: as many statements,
            # in the same places, about nothing.
            generator = np.random.default_rng(seed)
            self.sign = np.where(noticed, generator.choice([-1.0, 1.0], size=(n, width)), 0.0)
            strength = generator.random((n, width)) * noticed
        else:
            self.sign = np.where(noticed, np.sign(correlation), 0.0)
            strength = np.abs(correlation) * noticed
            if buckets is not None:
                minor, major = buckets
                strength = np.where(
                    strength >= major,
                    1.0,
                    np.where(strength >= minor, 0.67, np.where(strength > 0, 0.33, 0.0)),
                )
        self.strength = strength
        totals = strength.sum(axis=0, keepdims=True)
        self.pull = np.divide(strength, totals, out=np.zeros_like(strength), where=totals > 0)

    @property
    def claimed(self) -> int:
        """Return how many variable and output directions were named."""
        return int((self.sign != 0).sum())
