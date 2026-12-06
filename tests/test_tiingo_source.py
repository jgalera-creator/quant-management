
import pandas as pd
import pytest

from quantmgmt.data.sources.base import (
    DataSourceError,
    PriceField,
)
from quantmgmt.data.sources.tiingo import TiingoPriceSource


@pytest.fixture
def sample_records():
    return {
        "SPY": [
            {
                "date": "2020-01-02T00:00:00+00:00",
                "close": 320.0,
                "adjClose": 318.0,
            },
            {
                "date": "2020-01-03T00:00:00+00:00",
                "close": 322.0,
                "adjClose": 320.0,
            },
        ],
        "GLD": [
            {
                "date": "2020-01-02T00:00:00+00:00",
                "close": 140.0,
                "adjClose": 139.0,
            },
            {
                "date": "2020-01-03T00:00:00+00:00",
                "close": 142.0,
                "adjClose": 141.0,
            },
        ],
    }


def test_tiingo_name():
    assert TiingoPriceSource(api_key="test").name == "tiingo"


def test_adjusted_prices(monkeypatch, sample_records):
    source = TiingoPriceSource(api_key="test")

    monkeypatch.setattr(
        source,
        "_fetch_symbol",
        lambda symbol, start, end: sample_records[symbol],
    )

    result = source.get_prices(
        ["GLD", "SPY"],
        "2020-01-01",
        "2020-01-04",
    )

    assert result.columns.tolist() == ["GLD", "SPY"]
    assert result["SPY"].tolist() == [318.0, 320.0]
    assert result["GLD"].tolist() == [139.0, 141.0]
    assert result.index.tz is None


def test_unadjusted_prices(monkeypatch, sample_records):
    source = TiingoPriceSource(api_key="test")

    monkeypatch.setattr(
        source,
        "_fetch_symbol",
        lambda symbol, start, end: sample_records[symbol],
    )

    result = source.get_prices(
        ["SPY"],
        "2020-01-01",
        "2020-01-04",
        field=PriceField.CLOSE,
    )

    assert result["SPY"].tolist() == [320.0, 322.0]


def test_end_date_conversion(monkeypatch, sample_records):
    source = TiingoPriceSource(api_key="test")
    calls = []

    def fake_fetch(symbol, start, end):
        calls.append((symbol, start, end))
        return sample_records[symbol]

    monkeypatch.setattr(source, "_fetch_symbol", fake_fetch)

    source.get_prices(
        ["SPY"],
        "2020-01-01",
        "2020-01-04",
    )

    assert calls == [
        ("SPY", "2020-01-01", "2020-01-03")
    ]


def test_reject_future_observation(monkeypatch, sample_records):
    source = TiingoPriceSource(api_key="test")

    records = sample_records["SPY"] + [
        {
            "date": "2020-01-04T00:00:00+00:00",
            "close": 323.0,
            "adjClose": 321.0,
        }
    ]

    monkeypatch.setattr(
        source,
        "_fetch_symbol",
        lambda symbol, start, end: records,
    )

    with pytest.raises(ValueError):
        source.get_prices(
            ["SPY"],
            "2020-01-01",
            "2020-01-04",
        )


def test_reject_duplicate_dates(monkeypatch, sample_records):
    source = TiingoPriceSource(api_key="test")

    records = sample_records["SPY"] * 2

    monkeypatch.setattr(
        source,
        "_fetch_symbol",
        lambda symbol, start, end: records,
    )

    with pytest.raises(DataSourceError):
        source.get_prices(
            ["SPY"],
            "2020-01-01",
            "2020-01-04",
        )


def test_reject_empty_response(monkeypatch):
    source = TiingoPriceSource(api_key="test")

    monkeypatch.setattr(
        source,
        "_fetch_symbol",
        lambda symbol, start, end: [],
    )

    with pytest.raises(DataSourceError):
        source.get_prices(
            ["SPY"],
            "2020-01-01",
            "2020-01-04",
        )


def test_missing_api_key(monkeypatch):
    monkeypatch.delenv("TIINGO_API_KEY", raising=False)

    source = TiingoPriceSource()

    with pytest.raises(DataSourceError):
        source._fetch_symbol(
            "SPY",
            "2020-01-01",
            "2020-01-03",
        )


def test_invalid_date_range():
    source = TiingoPriceSource(api_key="test")

    with pytest.raises(ValueError):
        source.get_prices(
            ["SPY"],
            "2020-02-01",
            "2020-01-01",
        )
