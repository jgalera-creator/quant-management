
from __future__ import annotations

import pandas as pd


class TemporalIntegrityError(ValueError):
    """Invalid or inconsistent temporal information."""


def validate_availability(
    observations: pd.DataFrame,
    available_at: pd.DataFrame,
) -> None:
    """
    Validate point-in-time availability metadata.

    Both frames use dates x assets.

    available_at contains the earliest timestamp at
    which the observation could have been known.

    Missing observations may have NaT availability.
    """

    if not observations.index.equals(available_at.index):
        raise TemporalIntegrityError(
            "Observation and availability indices differ"
        )

    if not observations.columns.equals(available_at.columns):
        raise TemporalIntegrityError(
            "Observation and availability columns differ"
        )

    if not isinstance(observations.index, pd.DatetimeIndex):
        raise TemporalIntegrityError(
            "Observations require a DatetimeIndex"
        )

    if (
        observations.index.has_duplicates
        or not observations.index.is_monotonic_increasing
    ):
        raise TemporalIntegrityError(
            "Observation dates must be unique and sorted"
        )

    for asset in observations.columns:

        timestamps = pd.to_datetime(
            available_at[asset],
            utc=True,
            errors="raise",
        )

        present = observations[asset].notna()

        if timestamps[present].isna().any():
            raise TemporalIntegrityError(
                f"Missing availability: {asset}"
            )

        observed_dates = observations.index.tz_localize(
            "UTC"
        )

        too_early = (
            timestamps[present].array
            < observed_dates[present]
        )

        if too_early.any():
            raise TemporalIntegrityError(
                f"Availability precedes observation: {asset}"
            )


def asof_observations(
    observations: pd.DataFrame,
    available_at: pd.DataFrame,
    decision_time: str | pd.Timestamp,
) -> pd.DataFrame:
    """
    Return only observations available by decision_time.

    Preserves original dates and assets.
    Unavailable values become NaN.
    """

    validate_availability(
        observations,
        available_at,
    )

    cutoff = pd.Timestamp(decision_time)

    if cutoff.tz is None:
        raise TemporalIntegrityError(
            "decision_time must include a timezone"
        )

    cutoff = cutoff.tz_convert("UTC")

    result = observations.copy()

    for asset in result.columns:

        timestamps = pd.to_datetime(
            available_at[asset],
            utc=True,
        )

        unavailable = (
            timestamps.isna()
            | (timestamps > cutoff)
        )

        result.loc[
            unavailable.to_numpy(),
            asset,
        ] = float("nan")

    return result


def forward_returns(
    prices: pd.DataFrame,
    horizon: int = 1,
) -> pd.DataFrame:
    """
    Forward returns for predictive evaluation.

    A value at date t represents the return
    between t and t+horizon.

    These values are labels, never signal inputs.
    """

    if horizon < 1:
        raise ValueError("horizon must be positive")

    if prices.empty:
        raise ValueError("prices cannot be empty")

    if (
        not isinstance(prices.index, pd.DatetimeIndex)
        or prices.index.has_duplicates
        or not prices.index.is_monotonic_increasing
    ):
        raise TemporalIntegrityError(
            "Invalid price date index"
        )

    if (
        not prices.apply(
            lambda column: pd.api.types.is_numeric_dtype(column)
        ).all()
    ):
        raise TypeError("prices must be numeric")

    return prices.shift(-horizon) / prices - 1.0
