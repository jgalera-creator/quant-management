
from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd
from scipy.stats import norm

from quantmgmt.signals.base import (
    SignalError,
    validate_signal_frame,
)


 
def winsorize(
    signals: pd.DataFrame,
    lower: float = 0.05,
    upper: float = 0.95,
) -> pd.DataFrame:
    """
    Cross-sectional winsorization.

    Quantiles are calculated independently at each date.
    NaN values are preserved.
    """
    validate_signal_frame(signals)

    if not (0 <= lower < upper <= 1):
        raise ValueError("Invalid winsorization quantiles")

    low = signals.quantile(lower, axis=1)
    high = signals.quantile(upper, axis=1)

    result = signals.clip(
        lower=low,
        upper=high,
        axis=0,
    )

    return result.astype(float)






def zscore(
    signals: pd.DataFrame,
) -> pd.DataFrame:
    """
    Cross-sectional z-score using population std (ddof=0).

    Dates with fewer than two observations or zero
    dispersion return NaN.
    """
    validate_signal_frame(signals)

    mean = signals.mean(axis=1)
    std = signals.std(axis=1, ddof=0)


    std = std.where(std > 0)

    result = signals.sub(mean, axis=0).div(std, axis=0)

    return result.astype(float)


def rank_to_normal(
    signals: pd.DataFrame,
) -> pd.DataFrame:
    """
    Convert cross-sectional ranks into normal scores.

    Uses rank / (N + 1), avoiding infinite tail values.
    Tied vaues receive average ranks.
    """
    validate_signal_frame(signals)


    ranks = signals.rank(
        axis=1,
        method="average",
        na_option="keep",
    )

    counts = signals.notna().sum(axis=1)

    probabilities = ranks.div(
        counts + 1,
        axis=0,
    )

    transformed = pd.DataFrame(
        norm.ppf(probabilities.to_numpy(dtype=float)),
        index=signals.index,
        columns=signals.columns,
    )

    return transformed


def neutralize_groups(
    signals: pd.DataFrame,
    groups: Mapping[str, str],
) -> pd.DataFrame:
    """
    Remove the cross-sectional mean within each group.

    For every date, subtact the mean of valid assets
    belonging to the same group.

    Group membership is assumed fixed and known.
    """
    validate_signal_frame(signals)

    if set(groups) != set(signals.columns):
        raise SignalError(
            "Every asset must have exactly one group"
        )

    if any(
        not isinstance(group, str) or not group
        for group in groups.values()
    ):
        raise SignalError("Invalid group identifier")

    result = pd.DataFrame(
        index=signals.index,
        columns=signals.columns,
        dtype=float,
    )

    unique_groups = sorted(set(groups.values()))

    for group in unique_groups:

        assets = [
            asset
            for asset in signals.columns
            if groups[asset] == group
        ]

        subset = signals[assets]

        group_mean = subset.mean(axis=1)

        result[assets] = subset.sub(
            group_mean,
            axis=0,
        )

    return result.reindex(
        columns=signals.columns
    )


def lag_signal(
    signals: pd.DataFrame,
    periods: int = 1,
) -> pd.DataFrame:
    """
    Shift signal values forward by a number of rows.

    A value at position t becomes available at
    position t + periods in the returned frame.

    This is an observation-based lag, not a calendar
    delay or an execution-price model.
    """
    validate_signal_frame(signals)

    if (
        isinstance(periods, bool)
        or not isinstance(periods, int)
        or periods < 1
    ):
        raise ValueError(
            "periods must be a positive integer"
        )

    return signals.shift(periods)
