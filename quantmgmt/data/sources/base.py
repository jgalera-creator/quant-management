
from __future__ import annotations

from abc import ABC, abstractmethod
from enum import Enum
from typing import Sequence

import pandas as pd


class PriceField(str, Enum):
    """Supported market-price representations."""

    CLOSE = "close"
    ADJUSTED_CLOSE = "adjusted_close"


class DataSourceError(RuntimeError):
    """Raised when a market-data source cannot fulfil a request."""




class PriceSource(ABC):
    """
    Common interface for historical market-data providers.

    Contract
    --------
    - Index: DatetimeIndex, timezone-naive, normalized to dates.
    - Columns: uppercase ticker symbols in the requested order.
    - Values: positive prices in the asset's quotation currency.
    - Dates: start inclusive, end exclusive.
    - Missing observations: NaN, never silently forward-filled.
    - No future data beyond the requested end date.

    A provider is responsible for normalizing its own response.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique identifier of the data provider."""

    @abstractmethod
    def get_prices(
        self,
        tickers: Sequence[str],
        start: str,
        end: str,
        field: PriceField = PriceField.ADJUSTED_CLOSE,
    ) -> pd.DataFrame:
        """Retrieve and normalize historical prices."""


def normalize_tickers(
    tickers: Sequence[str],
) -> list[str]:
    """Validate and normalize ticker symbols."""

    if isinstance(tickers, (str, bytes)):
        raise TypeError("tickers must be a sequence")

    normalized = []

    for ticker in tickers:
        if not isinstance(ticker, str):
            raise TypeError("tickers must contain strings")

        value = ticker.strip().upper()

        if not value:
            raise ValueError("ticker symbols cannot be empty")

        if value in normalized:
            raise ValueError(f"duplicate ticker: {value}")

        normalized.append(value)

    if not normalized:
        raise ValueError("at least one ticker is required")

    return normalized


def validate_prices(
    prices: pd.DataFrame,
    tickers: Sequence[str],
    start: str,
    end: str,
) -> pd.DataFrame:
    """
    Validate a normalized provider response.

    Returns a defensive copy in canonical column order.
    """

    requested = normalize_tickers(tickers)

    start_date = pd.Timestamp(start)
    end_date = pd.Timestamp(end)

    if start_date >= end_date:
        raise ValueError("start must precede end")

    if not isinstance(prices, pd.DataFrame):
        raise TypeError("prices must be a DataFrame")

    if not isinstance(prices.index, pd.DatetimeIndex):
        raise TypeError("prices must have a DatetimeIndex")

    if prices.index.tz is not None:
        raise ValueError("prices index must be timezone-naive")

    if prices.index.has_duplicates:
        raise ValueError("duplicate observation dates")

    if prices.columns.has_duplicates:
        raise ValueError("duplicate asset columns")

    if set(prices.columns) != set(requested):
        raise ValueError(
            "returned columns must match requested tickers"
        )

    result = prices.reindex(columns=requested).copy()

    # Normalize datetime precision across providers and CSV cache.
    # All observations represent calendar dates, not timestamps.
    result.index = pd.DatetimeIndex(
        result.index,
        dtype="datetime64[ns]",
    )

    result.index.name = "Date"

    if not result.index.is_monotonic_increasing:
        raise ValueError("dates must be sorted")

    if not (result.index == result.index.normalize()).all():
        raise ValueError("dates must be normalized")

    if (
        (result.index < start_date)
        | (result.index >= end_date)
    ).any():
        raise ValueError("provider returned dates outside request")

    for column in result.columns:
        if not pd.api.types.is_numeric_dtype(result[column]):
            raise TypeError(f"non-numeric prices: {column}")

        valid = result[column].dropna()

        if not valid.empty:
            if not valid.map(
                lambda value: pd.notna(value)
                and value != float("inf")
                and value != float("-inf")
                and value > 0
            ).all():
                raise ValueError(f"invalid prices: {column}")

    result.index.name = "Date"

    return result
