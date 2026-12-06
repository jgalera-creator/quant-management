
import pandas as pd
import numpy as np
import pytest

from quantmgmt.data.sources.base import (
    PriceField,
    PriceSource,
    normalize_tickers,
    validate_prices,
)



def test_normalize_tickers():
    assert normalize_tickers(
        [" spy ", "GLD"]
    ) == ["SPY", "GLD"]


def test_reject_duplicate_tickers():
    with pytest.raises(ValueError):
        normalize_tickers(["SPY", "spy"])

 

def test_price_field_values():
    assert PriceField.CLOSE.value == "close"
    assert PriceField.ADJUSTED_CLOSE.value == "adjusted_close"




def test_cannot_instantiate_abstract_source():
    with pytest.raises(TypeError):
        PriceSource()


def test_valid_prices_preserve_requested_order():
    dates = pd.to_datetime([
        "2020-01-02",
        "2020-01-03",
    ])

    prices = pd.DataFrame(
        {
            "GLD": [140.0, 141.0],
            "SPY": [320.0, 321.0],
        },
        index=dates,
    )


    result = validate_prices(
        prices,
        ["SPY", "GLD"],
        "2020-01-01",
        "2020-01-04",
    )

    assert result.columns.tolist() == ["SPY", "GLD"]
    assert result.index.name == "Date"




def test_reject_future_observations():
    prices = pd.DataFrame(
        {"SPY": [100.0]},
        index=pd.to_datetime(["2020-02-01"]),
    )

    with pytest.raises(ValueError):
        validate_prices(
            prices,
            ["SPY"],
            "2020-01-01",
            "2020-02-01",
        )



def test_reject_invalid_prices():
    prices = pd.DataFrame(
        {"SPY": [100.0, -1.0]},
        index=pd.to_datetime([
            "2020-01-02",
            "2020-01-03",
        ]),
    )

    with pytest.raises(ValueError):
        validate_prices(
            prices,
            ["SPY"],
            "2020-01-01",
            "2020-01-04",
        )


def test_reject_duplicate_dates():
    prices = pd.DataFrame(
        {"SPY": [100.0, 101.0]},
        index=pd.to_datetime([
            "2020-01-02",
            "2020-01-02",
        ]),
    )

    with pytest.raises(ValueError):
        validate_prices(
            prices,
            ["SPY"],
            "2020-01-01",
            "2020-01-04",
        )



def test_normalize_datetime_precision():
    dates = pd.to_datetime(
        ["2020-01-02", "2020-01-03"]
    ).as_unit("s")

    prices = pd.DataFrame(
        {"SPY": [100.0, 101.0]},
        index=dates,
    )

    result = validate_prices(
        prices,
        ["SPY"],
        "2020-01-01",
        "2020-01-04",
    )

    assert result.index.dtype == np.dtype("datetime64[ns]")