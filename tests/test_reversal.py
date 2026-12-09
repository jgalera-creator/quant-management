import pandas as pd
import pytest
from quantmgmt.signals.library.reversal import Reversal1M

@pytest.fixture
def monthly_prices():
    dates = pd.date_range(
        "2020-01-31",
        periods=5,
        freq="ME",
    )

    return pd.DataFrame(
        {
            "SPY": [100.0, 110.0, 99.0, 108.9, 100.0],
            "GLD": [100.0, 95.0, 100.0, 98.0, 102.0],
        },
        index=dates,
    )


def test_name_and_lookback():
    signal = Reversal1M()

    assert signal.name == "reversal_1m"
    assert signal.lookback == 2


def test_reversal_formula(monthly_prices):
    result = Reversal1M().compute(monthly_prices)

    # SPY rises 10% in February:
    # reversal score is -10%.
    assert result.iloc[1]["SPY"] == pytest.approx(-0.10)

    # SPY falls 10% in March:
    # reversal score is +10%.
    assert result.iloc[2]["SPY"] == pytest.approx(0.10)


def test_higher_score_for_recent_loser(monthly_prices):
    result = Reversal1M().compute(monthly_prices)

    assert result.iloc[1]["GLD"] > result.iloc[1]["SPY"]


def test_first_month_is_nan(monthly_prices):
    result = Reversal1M().compute(monthly_prices)

    assert result.iloc[0].isna().all()


def test_no_lookahead(monthly_prices):
    signal = Reversal1M()

    full = signal.compute(monthly_prices)

    for cutoff in range(2, len(monthly_prices) + 1):
        partial = signal.compute(
            monthly_prices.iloc[:cutoff]
        )

        pd.testing.assert_frame_equal(
            partial,
            full.iloc[:cutoff],
            check_freq=False,
        )


def test_future_prices_do_not_change_past(monthly_prices):
    changed = monthly_prices.copy()
    changed.iloc[-1, 0] *= 3

    signal = Reversal1M()

    original = signal.compute(monthly_prices)
    altered = signal.compute(changed)

    pd.testing.assert_frame_equal(
        original.iloc[:-1],
        altered.iloc[:-1],
        check_freq=False,
    )


def test_does_not_modify_input(monthly_prices):
    original = monthly_prices.copy(deep=True)

    Reversal1M().compute(monthly_prices)

    pd.testing.assert_frame_equal(
        monthly_prices,
        original,
    )
