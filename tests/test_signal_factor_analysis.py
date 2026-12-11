import numpy as np
import pandas as pd
import pytest

from quantmgmt.signals.factor_analysis import (
    prepare_long_short_factor_data,
    run_long_short_factor_regressions,
)


@pytest.fixture
def factor_example():
    decisions = pd.date_range(
        "2020-01-31",
        periods=48,
        freq="ME",
    )

    realization_months = (
        decisions + pd.offsets.MonthEnd(1)
    )

    rng = np.random.default_rng(42)

    market = rng.normal(0.005, 0.04, len(decisions))

    # Exact synthetic relation, with nonzero RF.
    # We expect RF not to be subtracted twice.
    returns = pd.Series(
        0.002 + 1.5 * market,
        index=decisions,
        name="long_short",
    )

    factors = pd.DataFrame(
        {
            "Mkt-RF": market,
            "RF": np.full(len(decisions), 0.001),
        },
        index=realization_months.to_period("M").to_timestamp(),
    )

    return returns, factors


def test_returns_move_to_realization_month(factor_example):
    returns, factors = factor_example

    realized, prepared = prepare_long_short_factor_data(
        returns,
        factors,
    )

    assert realized.index[0] == pd.Timestamp("2020-02-29")
    assert prepared.index[0] == pd.Timestamp("2020-02-29")


def test_rf_zero_for_self_financing_spread(factor_example):
    returns, factors = factor_example

    _, prepared = prepare_long_short_factor_data(
        returns,
        factors,
    )

    assert (prepared["RF"] == 0).all()
    assert (factors["RF"] == 0.001).all()


def test_recovers_synthetic_alpha_and_beta(factor_example):
    returns, factors = factor_example

    result = run_long_short_factor_regressions(
        returns,
        factors,
        models=("capm",),
    )

    assert result.loc["capm", "beta_Mkt-RF"] == pytest.approx(
        1.5,
        abs=1e-8,
    )

    assert result.loc["capm", "alpha_annual"] == pytest.approx(
        0.002 * 12,
        abs=1e-8,
    )

    assert result.loc["capm", "n_obs"] == 48


def test_inputs_are_unchanged(factor_example):
    returns, factors = factor_example

    old_returns = returns.copy(deep=True)
    old_factors = factors.copy(deep=True)

    run_long_short_factor_regressions(
        returns,
        factors,
        models=("capm",),
    )

    pd.testing.assert_series_equal(
        returns,
        old_returns,
    )

    pd.testing.assert_frame_equal(
        factors,
        old_factors,
    )


def test_reject_duplicate_factor_month(factor_example):
    returns, factors = factor_example

    duplicated = pd.concat(
        [factors, factors.iloc[[0]]]
    ).sort_index()

    with pytest.raises(ValueError):
        prepare_long_short_factor_data(
            returns,
            duplicated,
        )
