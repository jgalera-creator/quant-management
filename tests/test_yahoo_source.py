
import pandas as pd
import pytest

from quantmgmt.data.sources.base import (
    DataSourceError,
    PriceField,
)
from quantmgmt.data.sources.yahoo import YahooPriceSource


@pytest.fixture
def yahoo_response():
    dates = pd.to_datetime([
        "2020-01-02",
        "2020-01-03",
    ])

    columns = pd.MultiIndex.from_tuples([
        ("Close", "SPY"),
        ("Close", "GLD"),
        ("Adj Close", "SPY"),
        ("Adj Close", "GLD"),
    ])

    return pd.DataFrame(
        [
            [320.0, 140.0, 318.0, 139.0],
            [322.0, 142.0, 320.0, 141.0],
        ],
        index=dates,
        columns=columns,
    )


def test_yahoo_source_name():
    assert YahooPriceSource().name == "yahoo"


def test_yahoo_adjusted_prices(
    monkeypatch,
    yahoo_response,
):
    calls = []

    def fake_download(**kwargs):
        calls.append(kwargs)
        return yahoo_response

    monkeypatch.setattr(
        "quantmgmt.data.sources.yahoo.yf.download",
        fake_download,
    )

    result = YahooPriceSource().get_prices(
        ["GLD", "SPY"],
        "2020-01-01",
        "2020-01-04",
    )

    assert result.columns.tolist() == ["GLD", "SPY"]
    assert result["SPY"].tolist() == [318.0, 320.0]
    assert result["GLD"].tolist() == [139.0, 141.0]

    assert calls[0]["auto_adjust"] is False
    assert calls[0]["interval"] == "1d"
    assert calls[0]["threads"] is False


def test_yahoo_unadjusted_close(
    monkeypatch,
    yahoo_response,
):
    monkeypatch.setattr(
        "quantmgmt.data.sources.yahoo.yf.download",
        lambda **kwargs: yahoo_response,
    )

    result = YahooPriceSource().get_prices(
        ["SPY", "GLD"],
        "2020-01-01",
        "2020-01-04",
        field=PriceField.CLOSE,
    )

    assert result["SPY"].tolist() == [320.0, 322.0]
    assert result["GLD"].tolist() == [140.0, 142.0]


def test_yahoo_single_ticker_flat_response(
    monkeypatch,
):
    raw = pd.DataFrame(
        {
            "Close": [100.0],
            "Adj Close": [98.0],
        },
        index=pd.to_datetime(["2020-01-02"]),
    )

    monkeypatch.setattr(
        "quantmgmt.data.sources.yahoo.yf.download",
        lambda **kwargs: raw,
    )

    result = YahooPriceSource().get_prices(
        ["SPY"],
        "2020-01-01",
        "2020-01-03",
    )

    assert result.columns.tolist() == ["SPY"]
    assert result.iloc[0, 0] == 98.0


def test_yahoo_missing_ticker_rejected(
    monkeypatch,
    yahoo_response,
):
    incomplete = yahoo_response.drop(
        columns="GLD",
        level=1,
    )

    monkeypatch.setattr(
        "quantmgmt.data.sources.yahoo.yf.download",
        lambda **kwargs: incomplete,
    )

    with pytest.raises(DataSourceError):
        YahooPriceSource().get_prices(
            ["SPY", "GLD"],
            "2020-01-01",
            "2020-01-04",
        )


def test_yahoo_download_failure(
    monkeypatch,
):
    def failed_download(**kwargs):
        raise ConnectionError("network unavailable")

    monkeypatch.setattr(
        "quantmgmt.data.sources.yahoo.yf.download",
        failed_download,
    )

    with pytest.raises(DataSourceError):
        YahooPriceSource().get_prices(
            ["SPY"],
            "2020-01-01",
            "2020-01-04",
        )


def test_yahoo_future_dates_rejected(
    monkeypatch,
    yahoo_response,
):
    future = yahoo_response.copy()
    future.index = pd.to_datetime([
        "2020-01-02",
        "2020-01-04",
    ])

    monkeypatch.setattr(
        "quantmgmt.data.sources.yahoo.yf.download",
        lambda **kwargs: future,
    )

    with pytest.raises(DataSourceError):
        YahooPriceSource().get_prices(
            ["SPY", "GLD"],
            "2020-01-01",
            "2020-01-04",
        )


def test_yahoo_invalid_date_range():
    with pytest.raises(ValueError):
        YahooPriceSource().get_prices(
            ["SPY"],
            "2020-01-05",
            "2020-01-01",
        )
