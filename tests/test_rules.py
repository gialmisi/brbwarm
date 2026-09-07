"""The rule-set data contract: sparse antecedents, ignorance, and validation."""

import pytest

from brbwarm.prior.rules import Referential


def test_referential_anchoring_splits_the_unit_interval_in_thirds():
    assert Referential.LOW.band == pytest.approx((0.0, 1 / 3))
    assert Referential.MEDIUM.band == pytest.approx((1 / 3, 2 / 3))
    assert Referential.HIGH.band == pytest.approx((2 / 3, 1.0))
    assert Referential.MEDIUM.midpoint == pytest.approx(0.5)
