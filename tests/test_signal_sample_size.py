import math
import pytest

from quantmgmt.signals.sample_size import (
    estimate_months_for_positive_t,
)


def test_required_months_for_known_t():
    result = estimate_months_for_positive_t(
        mean_ic=0.02,
        observed_t=1.0,
        observed_months=100,
    )

    assert result == 400


def test_already_above_target():
    result = estimate_months_for_positive_t(
        mean_ic=0.05,
        observed_t=3.0,
        observed_months=100,
    )

    assert result == 100


def test_negative_ic_cannot_reach_positive_target():
    result = estimate_months_for_positive_t(
        mean_ic=-0.02,
        observed_t=-1.0,
        observed_months=100,
    )

    assert math.isinf(result)


def test_zero_t_returns_infinity():
    result = estimate_months_for_positive_t(
        mean_ic=0.01,
        observed_t=0.0,
        observed_months=100,
    )

    assert math.isinf(result)


def test_reject_invalid_months():
    with pytest.raises(ValueError):
        estimate_months_for_positive_t(
            mean_ic=0.02,
            observed_t=1.0,
            observed_months=1,
        )


def test_reject_invalid_target():
    with pytest.raises(ValueError):
        estimate_months_for_positive_t(
            mean_ic=0.02,
            observed_t=1.0,
            observed_months=100,
            target_t=0,
        )
