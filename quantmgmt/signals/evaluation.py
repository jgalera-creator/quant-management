from __future__ import annotations
import numpy as np
import pandas as pd

from quantmgmt.signals.base import (
    SignalError,
    validate_signal_frame,
)


def rank_ic(
    signals: pd.DataFrame,
    future_returns: pd.DataFrame,
    min_assets: int = 5,
) -> pd.Series:
    """
    Cross-sectional Spearman Rank IC.

    Parameters
    ----------
    signals:
        Signal scores indexed by decision date.

    future_returns:
        Returns realized AFTER each decision date,
        indexed by that same decision date.

    min_assets:
        Minimum number of valid aset pairs.

    Returns
    -------
    pd.Series
        Rank IC at each decision date.

    Notes
    -----
    This function assumes future_returns were already
    aligned correctly. It does not construct labels.
    Constant cross-sections produce NaN, not zero.
    """

    validate_signal_frame(signals)
    validate_signal_frame(future_returns)

    if (
        isinstance(min_assets, bool)
        or not isinstance(min_assets, int)
        or min_assets < 3
    ):
        raise ValueError(
            "min_assets must be an integer >= 3"
        )

    if not signals.index.equals(future_returns.index):
        raise SignalError(
            "Signal and return dates must match"
        )

    if not signals.columns.equals(future_returns.columns):
        raise SignalError(
            "Signal and return assets must match"
        )

    values = []

    for date in signals.index:

        scores = signals.loc[date]
        returns = future_returns.loc[date]

        valid = scores.notna() & returns.notna()

        if valid.sum() < min_assets:
            values.append(np.nan)
            continue

        x = scores.loc[valid]
        y = returns.loc[valid]

        if x.nunique() < 2 or y.nunique() < 2:
            values.append(np.nan)
            continue

        values.append(
            float(x.corr(y, method="spearman"))
        )

    result = pd.Series(
        values,
        index=signals.index,
        name="rank_ic",
        dtype=float,
    )

    return result


def summarize_ic(
    ic: pd.Series,
    periods_per_year: int = 12,
) -> pd.Series:
    """
    Summarize historical Rak IC.

    The t-statistic is a conventional naive estimate,
    not autocorrelation-robust.
    """

    if (
        isinstance(periods_per_year, bool)
        or not isinstance(periods_per_year, int)
        or periods_per_year < 1
    ):
        raise ValueError(
            "periods_per_year must be positive"
        )

    if not isinstance(ic, pd.Series):
        raise TypeError("ic must be a Series")

    if not pd.api.types.is_numeric_dtype(ic):
        raise TypeError("ic must be numeric")

    values = ic.dropna().astype(float)

    if not np.isfinite(values.to_numpy()).all():
        raise ValueError("IC contains infinite values")

    n = len(values)

    mean = float(values.mean()) if n else np.nan

    std = (
        float(values.std(ddof=1))
        if n >= 2
        else np.nan
    )

    # A constant IC series has undefined dispersion-based
    # statistics, even if floating-point arithmetic produces
    # a tiny positive sample standard deviation.
    constant_ic = (
        n >= 2
        and np.all(
            values.to_numpy() == values.iloc[0]
        )
    )

    if (
        n >= 2
        and np.isfinite(std)
        and std > 0
        and not constant_ic
    ):

        icir = (
            np.sqrt(periods_per_year) * mean / std
        )

        t_stat = (
            mean / (std / np.sqrt(n))
        )

    else:
        icir = np.nan
        t_stat = np.nan

    positive_fraction = (
        float((values > 0).mean())
        if n
        else np.nan
    )

    return pd.Series({
        "ic_mean": mean,
        "ic_std": std,
        "icir_annual": icir,
        "t_stat_naive": t_stat,
        "positive_fraction": positive_fraction,
        "n_periods": n,
    })




def summarize_ic_hac(
    ic: pd.Series,
    max_lags: int = 3,
) -> pd.Series:
    """
    HAC (Newey-West) inference for the mean IC.

    Uses Bartlett weights and a fixed lag count.
    NaN observations are excluded.

    The t-statistic is asymptotic and descriptive;
    it is not a correction for multiple testing.
    """
    if not isinstance(ic, pd.Series):
        raise TypeError("ic must be a Series")

    if not pd.api.types.is_numeric_dtype(ic):
        raise TypeError("ic must be numeric")

    if (
        isinstance(max_lags, bool)
        or not isinstance(max_lags, int)
        or max_lags < 0
    ):
        raise ValueError("max_lags must be >= 0")

    values = ic.dropna().to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError("IC contains infinite values")

    n = len(values)
    mean = float(np.mean(values)) if n else np.nan

    result = {
        "ic_mean": mean,
        "hac_se": np.nan,
        "t_stat_hac": np.nan,
        "n_periods": n,
        "max_lags": max_lags,
    }

    if n < max_lags + 2:
        return pd.Series(result)

    # Exact constant series has undefined t-statistic.
    if np.all(values == values[0]):
        return pd.Series(result)

    centered = values - mean

    gamma_0 = np.dot(centered, centered) / n
    long_run_variance = gamma_0

    for lag in range(1, max_lags + 1):
        gamma = (
            np.dot(centered[lag:], centered[:-lag])
            / n
        )

        weight = 1.0 - lag / (max_lags + 1)

        long_run_variance += 2.0 * weight * gamma

    if long_run_variance <= 0:
        return pd.Series(result)

    standard_error = np.sqrt(long_run_variance / n)

    result["hac_se"] = float(standard_error)
    result["t_stat_hac"] = float(mean / standard_error)

    return pd.Series(result)
