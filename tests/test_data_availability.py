
import numpy as np
import pandas as pd
import pytest

from quantmgmt.data.availability import (
    TemporalIntegrityError,
    validate_availability,
    asof_observations,
    forward_returns,
)


@pytest.fixture
def temporal_data():
    dates = pd.to_datetime([
        "2020-01-02",
        "2020-01-03",
        "2020-01-06",
    ])

    prices = pd.DataFrame(
        {
            "SPY": [100.0, 102.0, 103.0],
            "GLD": [140.0, 141.0, 142.0],
        },
        index=dates,
    )

    # Example availability timestamps, explicitly UTC.
    availability = pd.DataFrame(
        {
            "SPY": pd.to_datetime([
                "2020-01-02T22:00:00Z",
                "2020-01-03T22:00:00Z",
                "2020-01-06T22:00:00Z",
            ]),
            "GLD": pd.to_datetime([
                "2020-01-02T22:00:00Z",
                "2020-01-03T22:00:00Z",
                "2020-01-06T22:00:00Z",
            ]),
        },
        index=dates,
    )

    return prices, availability


def test_valid_availability(temporal_data):
    prices, availability = temporal_data

    validate_availability(prices, availability)


def test_asof_excludes_future_information(temporal_data):
    prices, availability = temporal_data

    result = asof_observations(
        prices,
        availability,
        "2020-01-03T20:00:00Z",
    )

    assert result.loc["2020-01-02", "SPY"] == 100.0
    assert np.isnan(result.loc["2020-01-03", "SPY"])
    assert np.isnan(result.loc["2020-01-06", "SPY"])


def test_asof_includes_newly_available_data(temporal_data):
    prices, availability = temporal_data

    result = asof_observations(
        prices,
        availability,
        "2020-01-03T22:30:00Z",
    )

    assert result.loc["2020-01-03", "SPY"] == 102.0
    assert np.isnan(result.loc["2020-01-06", "SPY"])


def test_reject_availability_before_observation(temporal_data):
    prices, availability = temporal_data

    availability.loc[
        "2020-01-03", "SPY"
    ] = pd.Timestamp("2020-01-02T10:00:00Z")

    with pytest.raises(TemporalIntegrityError):
        validate_availability(prices, availability)


def test_reject_missing_availability(temporal_data):
    prices, availability = temporal_data

    availability.loc["2020-01-03", "SPY"] = pd.NaT

    with pytest.raises(TemporalIntegrityError):
        validate_availability(prices, availability)


def test_forward_returns():
    dates = pd.to_datetime([
        "2020-01-02",
        "2020-01-03",
        "2020-01-06",
    ])

    prices = pd.DataFrame(
        {"SPY": [100.0, 110.0, 121.0]},
        index=dates,
    )

    result = forward_returns(prices)

    assert result.loc["2020-01-02", "SPY"] == pytest.approx(0.10)
    assert result.loc["2020-01-03", "SPY"] == pytest.approx(0.10)
    assert pd.isna(result.loc["2020-01-06", "SPY"])


def test_forward_returns_reject_zero_horizon(temporal_data):
    prices, _ = temporal_data

    with pytest.raises(ValueError):
        forward_returns(prices, horizon=0)


def test_reject_naive_decision_time(temporal_data):
    prices, availability = temporal_data

    with pytest.raises(TemporalIntegrityError):
        asof_observations(
            prices,
            availability,
            "2020-01-03",
        )
