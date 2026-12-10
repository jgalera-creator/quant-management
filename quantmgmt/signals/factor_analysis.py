from __future__ import annotations
import pandas as pd
from quantmgmt.analytics.factors import run_factor_regression


FACTOR_MODELS = (
    "capm",
    "ff3",
    "carhart4",
    "ff5",
)


def prepare_long_short_factor_data(
    decision_date_returns: pd.Series,
    factors: pd.DataFrame,
) -> tuple[pd.Series, pd.DataFrame]:
    """
    Prepare factor regression inputs for a self-financing
    long-short spread.

    decision_date_returns[t] is the return earned from
    month-end t to month-end t+1.

    Fama-French factors are indexed by their realized
    calendar month.

    We move the strategy returns to the realization month,
    normalize factor dates to month-end, and set RF=0 in
    a copy, because the spread is already an excess
    return under the zero-net-investment convention.

    Financing and short-borrow costs are not modeled.
    """
    if not isinstance(decision_date_returns, pd.Series):
        raise TypeError("Returns must be a Series")

    if not isinstance(factors, pd.DataFrame):
        raise TypeError("Factors must be a DataFrame")

    if "RF" not in factors.columns:
        raise ValueError("Missing RF factor")

    if not isinstance(
        decision_date_returns.index,
        pd.DatetimeIndex,
    ):
        raise TypeError("Returns require DatetimeIndex")

    if not isinstance(factors.index, pd.DatetimeIndex):
        raise TypeError("Factors require DatetimeIndex")

    if (
        decision_date_returns.index.has_duplicates
        or factors.index.has_duplicates
    ):
        raise ValueError("Duplicate dates are not allowed")

    if not decision_date_returns.index.is_monotonic_increasing:
        raise ValueError("Returns dates must be sorted")

    if not factors.index.is_monotonic_increasing:
        raise ValueError("Factor dates must be sorted")

    if not decision_date_returns.index.is_month_end.all():
        raise ValueError("Decision dates must be month-end")

    realized_returns = decision_date_returns.copy()

    # A decision at the end of January earns its
    # forward return during February.
    realized_returns.index = (
        realized_returns.index + pd.offsets.MonthEnd(1)
    )

    factor_frame = factors.copy()

    factor_frame.index = (
        factor_frame.index.to_period("M").to_timestamp("M")
    )

    if factor_frame.index.has_duplicates:
        raise ValueError(
            "Multiple factor observations in the same month"
        )

    # run_factor_regression() subtracts RF internally.
    # A zero-net-investment spread needs no additional
    # RF deduction under our simplified convention.
    factor_frame["RF"] = 0.0

    return realized_returns, factor_frame


def run_long_short_factor_regressions(
    decision_date_returns: pd.Series,
    factors: pd.DataFrame,
    models: tuple[str, ...] = FACTOR_MODELS,
) -> pd.DataFrame:
    """
    Reuse the P2 factor regression implementation.

    Returns one row per factor model.
    """
    returns, aligned_factors = (
        prepare_long_short_factor_data(
            decision_date_returns,
            factors,
        )
    )

    results = []

    for model in models:
        result = run_factor_regression(
            returns=returns,
            factors=aligned_factors,
            model=model,
            periods_per_year=12,
        )

        result.name = model
        results.append(result)

    return pd.DataFrame(results)
