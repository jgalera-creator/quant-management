import numpy as np
import pandas as pd
import pytest

from quantmgmt.signals.library.reversal import Reversal1M
from quantmgmt.signals.lookahead import compare_reversal_lookahead
from quantmgmt.data.availability import forward_returns


def test_future_reversal_produces_perfect_negative_ic():
    dates = pd.date_range(
        "2020-01-31",
        periods=16,
        freq="ME",
    )

    rates = np.array([0.01, 0.02, 0.03, 0.04, 0.05])

    prices = pd.DataFrame(
        {
            f"A{i}": 100 * (1 + rate) ** np.arange(16)
            for i, rate in enumerate(rates)
        },
        index=dates,
    )

    scores = Reversal1M().compute(prices)
    labels = forward_returns(prices, horizon=1)

    result = compare_reversal_lookahead(
        scores,
        labels,
        min_assets=5,
    )

    valid = result["leaked_ic"].dropna()

    assert len(valid) == 15
    assert np.allclose(valid, -1.0)


def test_leakage_does_not_change_original_scores():
    dates = pd.date_range(
        "2020-01-31",
        periods=16,
        freq="ME",
    )

    prices = pd.DataFrame(
        {
            "A": 100 * 1.01 ** np.arange(16),
            "B": 100 * 1.02 ** np.arange(16),
            "C": 100 * 1.03 ** np.arange(16),
            "D": 100 * 1.04 ** np.arange(16),
            "E": 100 * 1.05 ** np.arange(16),
        },
        index=dates,
    )

    scores = Reversal1M().compute(prices)
    labels = forward_returns(prices, horizon=1)

    original_scores = scores.copy(deep=True)
    original_labels = labels.copy(deep=True)

    compare_reversal_lookahead(
        scores,
        labels,
        min_assets=5,
    )

    pd.testing.assert_frame_equal(
        scores, original_scores
    )
    pd.testing.assert_frame_equal(
        labels, original_labels
    )
