from __future__ import annotations

import math


def estimate_months_for_positive_t(
    mean_ic: float,
    observed_t: float,
    observed_months: int,
    target_t: float = 2.0,
) -> float:
    """
    Exploratory sample-size extrapolation.

    Estimate how many monthly IC observations would
    be needed to atain a positive target t-statistic,
    assuming the observed IC and dependence structure
    remain unchanged.

    Returns infinity when the estimated IC is not
    positive, or observed t is not positive.

    This is not a statistical power calculation.
    """
    values = (mean_ic, observed_t, target_t)

    if not all(
        isinstance(value, (int, float))
        and math.isfinite(value)
        for value in values
    ):
        raise ValueError("Inputs must be finite")

    if (
        isinstance(observed_months, bool)
        or not isinstance(observed_months, int)
        or observed_months < 2
    ):
        raise ValueError("Invalid observed_months")

    if target_t <= 0:
        raise ValueError("target_t must be positive")

    if mean_ic <= 0 or observed_t <= 0:
        return math.inf

    required = observed_months * (
        target_t / observed_t
    ) ** 2

    return float(
        max(
            observed_months,
            math.ceil(required),
        )
    )
