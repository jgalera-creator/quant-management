import numpy as np
import pandas as pd
import pytest

from quantmgmt.signals.evaluation import signal_turnover


@pytest.fixture
def scores():
    dates = pd.date_range(
        "2020-01-31",
        periods=3,
        freq="ME",
    )

    assets = list("ABCDEFGHIJ")

    base = np.arange(1, 11, dtype=float)

    changed = base.copy()
    changed[0], changed[-1] = changed[-1], changed[0]

    return pd.DataFrame(
        [base, base.copy(), changed],
        index=dates,
        columns=assets,
    )


def test_output_columns(scores):
    result = signal_turnover(scores, min_assets=10)

    assert list(result.columns) == [
        "rank_autocorr",
        "target_turnover",
    ]


def test_first_month_has_no_previous_portfolio(scores):
    result = signal_turnover(scores, min_assets=10)

    assert result.iloc[0].isna().all()


def test_identical_rankings_have_correlation_one(scores):
    result = signal_turnover(scores, min_assets=10)

    assert result.iloc[1]["rank_autocorr"] == pytest.approx(
        1.0
    )


def test_unchanged_portfolio_has_zero_turnover(scores):
    result = signal_turnover(scores, min_assets=10)

    assert result.iloc[1]["target_turnover"] == pytest.approx(
        0.0
    )


def test_swapping_extreme_assets_creates_turnover(scores):
    result = signal_turnover(scores, min_assets=10)

    assert result.iloc[2]["target_turnover"] == pytest.approx(
        1.0
    )


def test_constant_signal_has_undefined_rank_correlation(scores):
    constant = scores * 0.0 + 1.0

    result = signal_turnover(
        constant,
        min_assets=10,
    )

    assert result["rank_autocorr"].isna().all()
    assert result["target_turnover"].isna().all()


def test_invalid_min_assets(scores):
    with pytest.raises(ValueError):
        signal_turnover(scores, min_assets=4)


def test_does_not_modify_input(scores):
    original = scores.copy(deep=True)

    signal_turnover(scores, min_assets=10)

    pd.testing.assert_frame_equal(
        scores,
        original,
    )
