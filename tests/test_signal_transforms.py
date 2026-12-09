
import numpy as np
import pandas as pd
import pytest

from quantmgmt.signals.base import SignalError
from quantmgmt.signals.transforms import (
    winsorize,
    zscore,
    rank_to_normal,
    neutralize_groups,
    lag_signal,
)


@pytest.fixture
def signals():
    dates = pd.to_datetime([
        "2020-01-31",
        "2020-02-28",
    ])

    return pd.DataFrame(
        {
            "SPY": [1.0, 5.0],
            "IWM": [2.0, 5.0],
            "GLD": [3.0, 5.0],
            "TLT": [100.0, np.nan],
        },
        index=dates,
    )


def test_winsorize_limits_extremes(signals):
    result = winsorize(
        signals,
        lower=0.25,
        upper=0.75,
    )

    assert result.loc["2020-01-31", "TLT"] < 100
    assert result.loc["2020-01-31", "SPY"] > 1


def test_winsorize_preserves_nan(signals):
    result = winsorize(signals)

    assert np.isnan(
        result.loc["2020-02-28", "TLT"]
    )


def test_reject_invalid_quantiles(signals):
    with pytest.raises(ValueError):
        winsorize(signals, lower=0.9, upper=0.1)


def test_zscore_zero_mean_unit_variance(signals):
    result = zscore(signals)

    first = result.iloc[0].dropna()

    assert first.mean() == pytest.approx(0.0)
    assert first.std(ddof=0) == pytest.approx(1.0)


def test_zscore_constant_cross_section_is_nan(signals):
    result = zscore(signals)

    assert result.iloc[1].isna().all()


def test_rank_normal_preserves_order(signals):
    result = rank_to_normal(signals)

    first = result.iloc[0]

    assert (
        first["SPY"]
        < first["IWM"]
        < first["GLD"]
        < first["TLT"]
    )


def test_rank_normal_handles_ties(signals):
    result = rank_to_normal(signals)

    assert result.loc["2020-02-28", "SPY"] == pytest.approx(
        result.loc["2020-02-28", "IWM"]
    )


def test_neutralize_group_means(signals):
    groups = {
        "SPY": "equity",
        "IWM": "equity",
        "GLD": "defensive",
        "TLT": "defensive",
    }

    result = neutralize_groups(
        signals,
        groups,
    )

    assert result.loc[
        "2020-01-31",
        ["SPY", "IWM"],
    ].mean() == pytest.approx(0.0)

    assert result.loc[
        "2020-01-31",
        ["GLD", "TLT"],
    ].mean() == pytest.approx(0.0)


def test_neutralize_rejects_missing_groups(signals):
    with pytest.raises(SignalError):
        neutralize_groups(
            signals,
            {"SPY": "equity"},
        )


def test_lag_signal_one_period(signals):
    result = lag_signal(signals, periods=1)

    assert result.iloc[0].isna().all()

    pd.testing.assert_series_equal(
        result.iloc[1],
        signals.iloc[0],
        check_names=False,
    )


def test_lag_rejects_zero_periods(signals):
    with pytest.raises(ValueError):
        lag_signal(signals, periods=0)


def test_transformations_do_not_mutate_input(signals):
    original = signals.copy(deep=True)

    winsorize(signals)
    zscore(signals)
    rank_to_normal(signals)
    lag_signal(signals)

    pd.testing.assert_frame_equal(
        signals,
        original,
    )


def test_transforms_do_not_use_future_rows(signals):
    """
    Changing a future observation must not affect
    a transformation's previous dates.
    """
    altered = signals.copy()
    altered.iloc[-1, 0] = 9999.0

    transforms = [
        winsorize,
        zscore,
        rank_to_normal,
    ]

    for transform in transforms:
        original = transform(signals)
        changed = transform(altered)

        pd.testing.assert_series_equal(
            original.iloc[0],
            changed.iloc[0],
        )
