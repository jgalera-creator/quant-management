import numpy as np
import pandas as pd
import pytest

from quantmgmt.signals.library.low_volatility import (
    LowVolatility12M,
)


@pytest.fixture
def monthly_prices():

    dates = pd.date_range(
        "2020-01-31",
        periods=24,
        freq="ME",
    )

    # Deterministic return paths with different risk.
    spy_returns = np.array(
        [0.04, -0.02, 0.05, -0.03] * 6
    )

    gld_returns = np.array(
        [0.015, 0.005, 0.012, -0.002] * 6
    )

    ief_returns = np.array(
        [0.003, 0.002, 0.004, 0.001] * 6
    )

    def build_prices(monthly_returns):
        return 100 * np.cumprod(
            np.concatenate([
                [1.0],
                1.0 + monthly_returns[:23],
            ])
        )

    return pd.DataFrame(
        {
            "SPY": build_prices(spy_returns),
            "GLD": build_prices(gld_returns),
            "IEF": build_prices(ief_returns),
        },
        index=dates,
    )


def test_name_and_lookback():
    signal = LowVolatility12M()

    assert signal.name == "low_volatility_12m"
    assert signal.lookback == 13


def test_first_twelve_scores_are_nan(monthly_prices):
    result = LowVolatility12M().compute(
        monthly_prices
    )

    assert result.iloc[:12].isna().all().all()
    assert result.iloc[12].notna().all()


def test_volatility_formula(monthly_prices):

    result = LowVolatility12M().compute(
        monthly_prices
    )

    returns = monthly_prices["SPY"].pct_change(
        fill_method=None
    )

    expected = -(
        returns.iloc[1:13].std(ddof=1)
        * np.sqrt(12)
    )

    assert result.iloc[12]["SPY"] == pytest.approx(
        expected
    )


def test_lowest_volatility_has_highest_score(
    monthly_prices,
):
    result = LowVolatility12M().compute(
        monthly_prices
    )

    row = result.iloc[12]

    assert row["IEF"] > row["GLD"] > row["SPY"]


def test_scores_are_nonpositive(monthly_prices):
    result = LowVolatility12M().compute(
        monthly_prices
    )

    assert (
        result.dropna().to_numpy() <= 0
    ).all()


def test_no_lookahead(monthly_prices):

    signal = LowVolatility12M()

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


def test_future_price_change_does_not_change_past(
    monthly_prices,
):
    altered = monthly_prices.copy()

    altered.iloc[-1, 0] *= 5.0

    signal = LowVolatility12M()

    original = signal.compute(monthly_prices)
    modified = signal.compute(altered)

    pd.testing.assert_frame_equal(
        original.iloc[:-1],
        modified.iloc[:-1],
        check_freq=False,
    )


def test_missing_return_invalidates_window(
    monthly_prices,
):
    altered = monthly_prices.copy()

    altered.loc[
        altered.index[6], "SPY"
    ] = np.nan

    result = LowVolatility12M().compute(altered)

    assert np.isnan(
        result.iloc[12]["SPY"]
    )


def test_input_not_modified(monthly_prices):

    original = monthly_prices.copy(deep=True)

    LowVolatility12M().compute(
        monthly_prices
    )

    pd.testing.assert_frame_equal(
        monthly_prices,
        original,
    )
