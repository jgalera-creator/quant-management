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



def ic_decay(
    signals: pd.DataFrame,
    prices: pd.DataFrame,
    max_horizon: int = 12,
    min_assets: int = 20,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Rank IC versus cumulative forward-return horizon.

    For horizon h:
        forward_return[t, h] = P[t+h] / P[t] - 1

    IMPORTANT:
    - Prices must contain ONLY the permitted research period.
    -  The function never extrapolates beyond the final price.
    - No forward returns are passed to signal computation.

    Returns
    -------
    ic_by_horizon:
        DataFrame, rows=decision dates, columns=horizons

    summary:
        DataFrame indexed by horizon, containing IC summary
        statistics and valid-observation counts.
    """
    from quantmgmt.data.availability import forward_returns

    validate_signal_frame(signals)
    validate_signal_frame(prices, require_positive=True)

    if (
        isinstance(max_horizon, bool)
        or not isinstance(max_horizon, int)
        or max_horizon < 1
    ):
        raise ValueError("max_horizon must be >= 1")

    if not signals.index.equals(prices.index):
        raise SignalError("Signal and price dates must match")

    if not signals.columns.equals(prices.columns):
        raise SignalError("Signal and price assets must match")

    ic_columns = {}
    summaries = []

    for horizon in range(1, max_horizon + 1):
        labels = forward_returns(
            prices,
            horizon=horizon,
        )

        ic = rank_ic(
            signals=signals,
            future_returns=labels,
            min_assets=min_assets,
        )

        ic_columns[horizon] = ic

        stats = summarize_ic(
            ic,
            periods_per_year=12,
        )

        summaries.append({
            "horizon_months": horizon,
            **stats.to_dict(),
        })

    ic_by_horizon = pd.DataFrame(
        ic_columns,
        index=signals.index,
    )

    ic_by_horizon.columns.name = "horizon_months"

    summary = pd.DataFrame(
        summaries
    ).set_index("horizon_months")

    return ic_by_horizon, summary





def incremental_ic_profile(
    signals: pd.DataFrame,
    prices: pd.DataFrame,
    max_horizon: int = 12,
    min_assets: int = 20,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Rank IC against each individual future month's return.

    Horizon h uses:
        P[t+h] / P[t+h-1] - 1

    The signal always remains fixed at decision date t.

    Only permitted research prices should be supplied.
    """
    validate_signal_frame(signals)
    validate_signal_frame(
        prices,
        require_positive=True,
    )

    if (
        isinstance(max_horizon, bool)
        or not isinstance(max_horizon, int)
        or max_horizon < 1
    ):
        raise ValueError("max_horizon must be >= 1")

    if not signals.index.equals(prices.index):
        raise SignalError("Dates must match")

    if not signals.columns.equals(prices.columns):
        raise SignalError("Assets must match")

    ic_columns = {}
    summary_rows = []

    for horizon in range(1, max_horizon + 1):

        future_end = prices.shift(-horizon)
        future_start = prices.shift(-(horizon - 1))

        # Individual monthly return, NOT cumulative.
        monthly_label = (
            future_end / future_start - 1.0
        )

        ic = rank_ic(
            signals=signals,
            future_returns=monthly_label,
            min_assets=min_assets,
        )

        ic_columns[horizon] = ic

        stats = summarize_ic(
            ic,
            periods_per_year=12,
        )

        summary_rows.append({
            "horizon_months": horizon,
            "ic_mean": stats["ic_mean"],
            "ic_std": stats["ic_std"],
            "n_periods": int(stats["n_periods"]),
        })

    ic_panel = pd.DataFrame(
        ic_columns,
        index=signals.index,
    )

    ic_panel.columns.name = "horizon_months"

    summary = pd.DataFrame(
        summary_rows
    ).set_index("horizon_months")

    return ic_panel, summary




def signal_correlation_matrix(
    signals: dict[str, pd.DataFrame],
    min_assets: int = 20,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Mean monthly cross-sectional Spearman correlations.

    Each pair of signals is compared using valid
    asset scores at the same decision date.

    Returns:
        mean_correlations:
            Average Spearman correlation per pair.

        observation_counts:
            Number of valid monthly correlations.
    """
    if not signals:
        raise ValueError("signals cannot be empty")

    if (
        isinstance(min_assets, bool)
        or not isinstance(min_assets, int)
        or min_assets < 3
    ):
        raise ValueError("min_assets must be >= 3")

    names = list(signals)

    reference = signals[names[0]]

    validate_signal_frame(reference)

    for name, frame in signals.items():
        validate_signal_frame(frame)

        if not frame.index.equals(reference.index):
            raise SignalError(
                f"Date mismatch for signal {name}"
            )

        if not frame.columns.equals(reference.columns):
            raise SignalError(
                f"Asset mismatch for signal {name}"
            )

    correlations = pd.DataFrame(
        np.nan,
        index=names,
        columns=names,
    )

    counts = pd.DataFrame(
        0,
        index=names,
        columns=names,
        dtype=int,
    )

    for i, name_a in enumerate(names):
        for name_b in names[i:]:

            frame_a = signals[name_a]
            frame_b = signals[name_b]

            monthly_correlations = []

            for date in reference.index:
                a = frame_a.loc[date]
                b = frame_b.loc[date]

                valid = a.notna() & b.notna()

                if valid.sum() < min_assets:
                    continue

                x = a.loc[valid]
                y = b.loc[valid]

                if x.nunique() < 2 or y.nunique() < 2:
                    continue

                monthly_correlations.append(
                    float(x.corr(y, method="spearman"))
                )

            if monthly_correlations:
                mean_corr = float(
                    np.mean(monthly_correlations)
                )
                count = len(monthly_correlations)
            else:
                mean_corr = np.nan
                count = 0

            correlations.loc[name_a, name_b] = mean_corr
            correlations.loc[name_b, name_a] = mean_corr

            counts.loc[name_a, name_b] = count
            counts.loc[name_b, name_a] = count

    return correlations, counts





def quintile_returns(
    signals: pd.DataFrame,
    future_returns: pd.DataFrame,
    min_assets: int = 20,
) -> pd.DataFrame:
    """
    Equal-weighted cross-sectional quintile returns.

    Q1: lowest signal scores.
    Q5: highest signal scores.
    LS: Q5 - Q1.

    Portfolio membership depends only on signal scores.
    Missing future returns do not cause retrospective
    replacement of selected assets.

    Dates where five meaningful quintiles cannot be
    formed return NaN.
    """
    validate_signal_frame(signals)
    validate_signal_frame(future_returns)

    if (
        isinstance(min_assets, bool)
        or not isinstance(min_assets, int)
        or min_assets < 5
    ):
        raise ValueError("min_assets must be >= 5")

    if not signals.index.equals(future_returns.index):
        raise SignalError("Dates must match")

    if not signals.columns.equals(future_returns.columns):
        raise SignalError("Assets must match")

    columns = ["Q1", "Q2", "Q3", "Q4", "Q5", "LS"]
    rows = []

    for date in signals.index:
        scores = signals.loc[date].dropna()
        returns = future_returns.loc[date]

        row = dict.fromkeys(columns, np.nan)

        if len(scores) < min_assets:
            rows.append(row)
            continue

        # Average ranks preserve ties.
        percentile_ranks = scores.rank(
            method="average",
            pct=True,
        )

        buckets = np.ceil(
            percentile_ranks * 5
        ).astype(int)

        # No artificial splitting of tied scores.
        if set(buckets.unique()) != {1, 2, 3, 4, 5}:
            rows.append(row)
            continue

        for quintile in range(1, 6):
            members = buckets.index[
                buckets == quintile
            ]

            realized = returns.loc[members]

            # Do not silently drop a selected asset.
            if realized.isna().any():
                continue

            row[f"Q{quintile}"] = float(
                realized.mean()
            )

        if pd.notna(row["Q1"]) and pd.notna(row["Q5"]):
            row["LS"] = row["Q5"] - row["Q1"]

        rows.append(row)

    return pd.DataFrame(
        rows,
        index=signals.index,
        columns=columns,
        dtype=float,
    )




def signal_turnover(
    signals: pd.DataFrame,
    min_assets: int = 20,
) -> pd.DataFrame:
    """
    Rank persistence and target-weight turnover.

    rank_autocorr:
        Cross-sectional Spearman correlation between
        scores at t-1 and t.

    target_turnover:
        Half the L1 distance between consecutive
        long-short quintile target portfolios.

    Does not model weight drift, executions or costs.
    """
    validate_signal_frame(signals)

    if (
        isinstance(min_assets, bool)
        or not isinstance(min_assets, int)
        or min_assets < 5
    ):
        raise ValueError("min_assets must be >= 5")

    autocorr_values = []
    turnover_values = []
    previous_weights = None

    for pos, date in enumerate(signals.index):
        current = signals.loc[date]

        # Rank persistence.
        rank_corr = np.nan

        if pos > 0:
            previous = signals.iloc[pos - 1]
            valid = current.notna() & previous.notna()

            if valid.sum() >= min_assets:
                x = previous.loc[valid]
                y = current.loc[valid]

                if x.nunique() >= 2 and y.nunique() >= 2:
                    rank_corr = float(
                        x.corr(y, method="spearman")
                    )

        autocorr_values.append(rank_corr)

        # Long-short target portfolio.
        weights = None
        scores = current.dropna()

        if len(scores) >= min_assets:
            ranks = scores.rank(
                method="average",
                pct=True,
            )

            buckets = np.ceil(ranks * 5).astype(int)

            if set(buckets.unique()) == {1, 2, 3, 4, 5}:
                bottom = buckets.index[buckets == 1]
                top = buckets.index[buckets == 5]

                weights = pd.Series(
                    0.0,
                    index=signals.columns,
                )

                weights.loc[bottom] = -1.0 / len(bottom)
                weights.loc[top] = 1.0 / len(top)

        turnover = np.nan

        if weights is not None and previous_weights is not None:
            turnover = float(
                (weights - previous_weights).abs().sum()
                / 2.0
            )

        turnover_values.append(turnover)
        previous_weights = weights

    return pd.DataFrame(
        {
            "rank_autocorr": autocorr_values,
            "target_turnover": turnover_values,
        },
        index=signals.index,
    )





def apply_turnover_costs(
    gross_returns: pd.Series,
    target_turnover: pd.Series,
    cost_bps: float,
) -> pd.DataFrame:
    """
    Illustrative net return after transaction costs.

    Turnover convention:
        T = 0.5 * sum(abs(target_weights_t
                          - target_weights_t_minus_1))

    Cost:
        2 * T * cost_bps / 10_000

    This is NOT a complete execution backtest.
    """
    if not isinstance(gross_returns, pd.Series):
        raise TypeError("gross_returns must be a Series")

    if not isinstance(target_turnover, pd.Series):
        raise TypeError("target_turnover must be a Series")

    if not gross_returns.index.equals(target_turnover.index):
        raise SignalError("Dates must match")

    if (
        not isinstance(cost_bps, (int, float))
        or isinstance(cost_bps, bool)
        or not np.isfinite(cost_bps)
        or cost_bps < 0
    ):
        raise ValueError("Invalid transaction cost")

    gross = gross_returns.astype(float)
    turnover = target_turnover.astype(float)

    if (
        np.isinf(gross.to_numpy()).any()
        or np.isinf(turnover.to_numpy()).any()
        or (turnover.dropna() < 0).any()
    ):
        raise ValueError("Invalid returns or turnover")

    costs = 2.0 * turnover * cost_bps / 10_000.0

    # If turnover is unavailable, net return is
    # unavailable. Never assume zero transaction cost.
    net = gross - costs

    return pd.DataFrame({
        "gross": gross,
        "turnover": turnover,
        "cost": costs,
        "net": net,
    })
