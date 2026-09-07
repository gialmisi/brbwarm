"""The referential vocabulary shared by decision and objective space."""

from enum import StrEnum


class Referential(StrEnum):
    """The qualitative referential values shared by decision and objective space.

    The unit interval is split into equal thirds, the same anchoring in both
    spaces: ``LOW = [0, 1/3]``, ``MEDIUM = [1/3, 2/3]``, ``HIGH = [2/3, 1]``.
    """

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"

    @property
    def band(self) -> tuple[float, float]:
        """Return the ``[lower, upper]`` interval this referential denotes."""
        index = list(Referential).index(self)
        return (index / 3.0, (index + 1) / 3.0)

    @property
    def midpoint(self) -> float:
        """Return the centre of `band`, the referential point itself."""
        lower, upper = self.band
        return 0.5 * (lower + upper)
