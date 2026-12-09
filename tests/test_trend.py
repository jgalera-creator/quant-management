import numpy as np
import pandas as pd
import pytest

from quantmgmt.signals.library.trend import (
    TimeSeriesMomentum12M,
)


@pytest.fixture
def monthly_prices():

    dates = pd.date_range(
        "2020-01-31",
        periods=20,
        freq="ME",
    )

    return pd.DataFrame(
        {
            "SPY": [100.0 * 1.02**i for i in range(20)],
            "TLT": [100.0 * 0.99**i for i in range(20)],
            "GLD": [100.0] * 20,
        },
        index=dates,
    )



def test_name_and_lookback():
    signal = TimeSeriesMomentum12M()

    assert signal.name == "time_series_momentum_12m"
    assert signal.lookback == 13


def test_first_twelve_scores_are_nan(monthly_prices):
    result = TimeSeriesMomentum12M().compute(
        monthly_prices
    )

    assert result.iloc[:12].isna().all().all()


def test_positive_trend(monthly_prices):
    result = TimeSeriesMomentum12M().compute(
        monthly_prices
    )

    assert result.iloc[12]["SPY"] == 1.0




def test_negative_trend(monthly_prices):
    result = TimeSeriesMomentum12M().compute(
        monthly_prices
    )

    assert result.iloc[12]["TLT"] == -1.0


def test_zero_trend(monthly_prices):
    result = TimeSeriesMomentum12M().compute(
        monthly_prices
    )
    assert result.iloc[12]["GLD"] == 0.0



def test_only_valid_signal_values(monthly_prices):
    result = TimeSeriesMomentum12M().compute(
        monthly_prices
    )

    values = result.to_numpy()
    values = values[~np.isnan(values)]

    assert set(np.unique(values)).issubset(
        {-1.0, 0.0, 1.0}
    )



def test_no_lookahead(monthly_prices):
    signal = TimeSeriesMomentum12M()

    full = signal.compute(monthly_prices)

    for cutoff in range(13, len(monthly_prices) + 1):
        partial = signal.compute(
            monthly_prices.iloc[:cutoff]
        )

        pd.testing.assert_frame_equal(
            partial,
            full.iloc[:cutoff],
            check_freq=False,
        )


def test_future_prices_do_not_change_past(
    monthly_prices,
):
    modified = monthly_prices.copy()

    modified.iloc[-1, 0] *= 100.0

    signal = TimeSeriesMomentum12M()

    original = signal.compute(monthly_prices)
    altered = signal.compute(modified)

    pd.testing.assert_frame_equal(
        original.iloc[:-1],
        altered.iloc[:-1],
        check_freq=False,
    )


def test_missing_historical_price_produces_nan(
    monthly_prices,
):
    modified = monthly_prices.copy()

    modified.loc[
        modified.index[0], "SPY"
    ] = np.nan

    result = TimeSeriesMomentum12M().compute(
        modified
    )

    assert np.isnan(result.iloc[12]["SPY"])



def test_input_not_modified(monthly_prices):
    original = monthly_prices.copy(deep=True)

    TimeSeriesMomentum12M().compute(
        monthly_prices
    )

    pd.testing.assert_frame_equal(
        monthly_prices,
        original,
    )
