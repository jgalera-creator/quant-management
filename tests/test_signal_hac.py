import numpy as np
import pandas as pd
import pytest
from quantmgmt.signals.evaluation import summarize_ic_hac


def test_hac_mean():
    ic = pd.Series([0.1, 0.2, -0.1, 0.3, 0.2, 0.1])

    result = summarize_ic_hac(ic, max_lags=1)

    assert result["ic_mean"] == pytest.approx(
        ic.mean()
    )


def test_hac_zero_lags_matches_naive_population_formula():
    ic = pd.Series([0.1, 0.2, -0.1, 0.3])

    result = summarize_ic_hac(ic, max_lags=0)

    expected_se = ic.std(ddof=0) / np.sqrt(len(ic))

    assert result["hac_se"] == pytest.approx(
        expected_se
    )


def test_hac_constant_ic_is_undefined():
    ic = pd.Series([0.1] * 12)

    result = summarize_ic_hac(ic)

    assert np.isnan(result["t_stat_hac"])
    assert np.isnan(result["hac_se"])


def test_hac_ignores_missing():
    ic = pd.Series(
        [0.1, np.nan, 0.2, -0.1, 0.3, 0.1, 0.2]
    )

    result = summarize_ic_hac(ic, max_lags=1)

    assert result["n_periods"] == 6
    assert np.isfinite(result["t_stat_hac"])


def test_hac_rejects_invalid_lags():
    with pytest.raises(ValueError):
        summarize_ic_hac(
            pd.Series([0.1, 0.2]),
            max_lags=-1,
        )


def test_hac_requires_enough_observations():
    ic = pd.Series([0.1, 0.2, 0.3])

    result = summarize_ic_hac(ic, max_lags=3)

    assert np.isnan(result["t_stat_hac"])


def test_hac_mean_difference():
    original = pd.Series(
        [0.1, 0.2, -0.1, 0.3, 0.2, 0.1]
    )

    adaptive = pd.Series(
        [0.08, 0.15, -0.05, 0.25, 0.17, 0.12]
    )

    difference = adaptive - original

    result = summarize_ic_hac(
        difference,
        max_lags=1,
    )

    assert result["ic_mean"] == pytest.approx(
        difference.mean()
    )
    assert np.isfinite(result["t_stat_hac"])
