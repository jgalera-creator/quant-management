
import numpy as np
import pandas as pd
import pytest

from quantmgmt.signals.library.momentum import Momentum121


@pytest.fixture
def monthly_prices():
    dates = pd.date_range(
        "2020-01-31",
        periods=18,
        freq="ME",
    )

    return pd.DataFrame(
        {
            "SPY": [100.0 * 1.02**i for i in range(18)],
            "GLD": [100.0 * 1.01**i for i in range(18)],
            "TLT": [100.0 * 0.995**i for i in range(18)],
        },
        index=dates,
    )


def test_signal_name_and_lookback():
    signal = Momentum121()

    assert signal.name == "momentum_12_1"
    assert signal.lookback == 13


def test_momentum_formula(monthly_prices):
    result = Momentum121().compute(monthly_prices)

    expected = (
        monthly_prices.iloc[11]["SPY"]
        / monthly_prices.iloc[0]["SPY"]
        - 1.0
    )

    assert result.iloc[12]["SPY"] == pytest.approx(
        expected
    )


def test_first_twelve_months_are_nan(monthly_prices):
    result = Momentum121().compute(monthly_prices)

    assert result.iloc[:12].isna().all().all()


def test_recent_month_is_excluded(monthly_prices):
    modified = monthly_prices.copy()

    modified.iloc[12, 0] *= 10.0

    original_signal = Momentum121().compute(
        monthly_prices
    )

    modified_signal = Momentum121().compute(
        modified
    )

    assert original_signal.iloc[12]["SPY"] == pytest.approx(
        modified_signal.iloc[12]["SPY"]
    )


def test_momentum_ranking(monthly_prices):
    result = Momentum121().compute(monthly_prices)

    row = result.iloc[-1]

    assert row["SPY"] > row["GLD"] > row["TLT"]


def test_no_lookahead(monthly_prices):
    signal = Momentum121()

    full = signal.compute(monthly_prices)

    for cutoff in range(13, len(monthly_prices) + 1):
        truncated = monthly_prices.iloc[:cutoff]

        partial = signal.compute(truncated)

        pd.testing.assert_frame_equal(
            partial,
            full.iloc[:cutoff],
            check_freq=False,
        )


def test_future_price_changes_do_not_affect_past(monthly_prices):
    modified = monthly_prices.copy()

    modified.iloc[-1] *= 100.0

    signal = Momentum121()

    original = signal.compute(monthly_prices)
    altered = signal.compute(modified)

    pd.testing.assert_frame_equal(
        original.iloc[:-1],
        altered.iloc[:-1],
        check_freq=False,
    )


def test_negative_momentum_is_valid(monthly_prices):
    result = Momentum121().compute(monthly_prices)

    assert result.iloc[-1]["TLT"] < 0


def test_input_not_modified(monthly_prices):
    original = monthly_prices.copy(deep=True)

    Momentum121().compute(monthly_prices)

    pd.testing.assert_frame_equal(
        monthly_prices,
        original,
    )
