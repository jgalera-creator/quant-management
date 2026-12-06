
from __future__ import annotations

from typing import Sequence

import pandas as pd
import yfinance as yf

from quantmgmt.data.sources.base import (
    DataSourceError,
    PriceField,
    PriceSource,
    normalize_tickers,
    validate_prices,
)


class YahooPriceSource(PriceSource):
    """Yahoo Finance daily closing-price adapter."""

    @property
    def name(self) -> str:
        return "yahoo"

    def get_prices(
        self,
        tickers: Sequence[str],
        start: str,
        end: str,
        field: PriceField = PriceField.ADJUSTED_CLOSE,
    ) -> pd.DataFrame:

        symbols = normalize_tickers(tickers)

        start_date = pd.Timestamp(start)
        end_date = pd.Timestamp(end)

        if (
            start_date.tz is not None
            or end_date.tz is not None
            or start_date >= end_date
        ):
            raise ValueError("invalid date range")

        try:
            field = PriceField(field)
        except ValueError as exc:
            raise ValueError("unsupported price field") from exc

        column_name = {
            PriceField.CLOSE: "Close",
            PriceField.ADJUSTED_CLOSE: "Adj Close",
        }[field]

        try:
            raw = yf.download(
                tickers=symbols,
                start=start_date.strftime("%Y-%m-%d"),
                end=end_date.strftime("%Y-%m-%d"),
                interval="1d",
                auto_adjust=False,
                progress=False,
                group_by="column",
                multi_level_index=True,
                threads=False,
                ignore_tz=True,
            )
        except Exception as exc:
            raise DataSourceError(
                "Yahoo Finance download failed"
            ) from exc

        if raw is None or raw.empty:
            raise DataSourceError(
                "Yahoo Finance returned no observations"
            )

        try:
            prices = self._extract_field(
                raw,
                symbols,
                column_name,
            )

            prices.index = pd.DatetimeIndex(prices.index)

            if prices.index.tz is not None:
                prices.index = prices.index.tz_localize(None)

            prices.index = prices.index.normalize()
            prices = prices.sort_index()

            # A row entirely unavailable across all assets
            # carries no usable market observation.
            prices = prices.dropna(how="all")

            return validate_prices(
                prices,
                tickers=symbols,
                start=start,
                end=end,
            )

        except (TypeError, ValueError, KeyError) as exc:
            raise DataSourceError(
                "Yahoo Finance returned invalid price data"
            ) from exc

    @staticmethod
    def _extract_field(
        raw: pd.DataFrame,
        symbols: list[str],
        column_name: str,
    ) -> pd.DataFrame:

        if isinstance(raw.columns, pd.MultiIndex):

            if raw.columns.nlevels != 2:
                raise ValueError(
                    "unexpected Yahoo column structure"
                )

            if column_name not in raw.columns.get_level_values(0):
                raise KeyError(
                    f"missing Yahoo field: {column_name}"
                )

            prices = raw[column_name].copy()

        else:
            if len(symbols) != 1:
                raise ValueError(
                    "flat columns with multiple tickers"
                )

            if column_name not in raw.columns:
                raise KeyError(
                    f"missing Yahoo field: {column_name}"
                )

            prices = raw[[column_name]].copy()
            prices.columns = symbols

        if prices.columns.has_duplicates:
            raise ValueError("duplicate Yahoo asset columns")

        if set(prices.columns) != set(symbols):
            raise ValueError(
                "Yahoo did not return every requested ticker"
            )

        return prices.reindex(columns=symbols)
