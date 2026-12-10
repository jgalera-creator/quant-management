import numpy as np
import pandas as pd
import pytest

from quantmgmt.signals.base import SignalError
from quantmgmt.signals.evaluation import apply_turnover_costs


@pytest.fixture
def example():
    dates = pd.date_range(
        "2020-01-31",
        periods=3,
        freq="ME",
    )

    gross = pd.Series(
        [0.01, 0.02, -0.01],
        index=dates,
    )

    turnover = pd.Series(
        [np.nan, 0.5, 1.0],
        index=dates,
    )

    return gross, turnover


def test_cost_formula(example):
    gross, turnover = example

    result = apply_turnover_costs(
        gross, turnover, cost_bps=10
    )

    assert result.iloc[1]["cost"] == pytest.approx(
        0.001
    )

    assert result.iloc[1]["net"] == pytest.approx(
        0.019
    )


def test_higher_cost_reduces_net_return(example):
    gross, turnover = example

    low = apply_turnover_costs(
        gross, turnover, cost_bps=5
    )

    high = apply_turnover_costs(
        gross, turnover, cost_bps=20
    )

    assert high.iloc[1]["net"] < low.iloc[1]["net"]


def test_first_month_remains_unavailable(example):
    gross, turnover = example

    result = apply_turnover_costs(
        gross, turnover, cost_bps=10
    )

    assert np.isnan(result.iloc[0]["net"])


def test_zero_cost_matches_gross_on_valid_months(example):
    gross, turnover = example

    result = apply_turnover_costs(
        gross, turnover, cost_bps=0
    )

    assert result["net"].dropna().equals(
        gross.iloc[1:]
    )


def test_reject_negative_cost(example):
    gross, turnover = example

    with pytest.raises(ValueError):
        apply_turnover_costs(
            gross, turnover, cost_bps=-1
        )


def test_reject_misaligned_dates(example):
    gross, turnover = example

    with pytest.raises(SignalError):
        apply_turnover_costs(
            gross, turnover.iloc[:-1], cost_bps=5
        )


def test_inputs_are_unchanged(example):
    gross, turnover = example

    original_gross = gross.copy(deep=True)
    original_turnover = turnover.copy(deep=True)

    apply_turnover_costs(
        gross, turnover, cost_bps=10
    )

    pd.testing.assert_series_equal(
        gross, original_gross
    )

    pd.testing.assert_series_equal(
        turnover, original_turnover
    )
