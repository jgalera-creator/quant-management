
from __future__ import annotations

import json
import os
from datetime import timedelta
from typing import Sequence
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

import pandas as pd

from quantmgmt.data.sources.base import (
    DataSourceError,
    PriceField,
    PriceSource,
    normalize_tickers,
    validate_prices,
)


class TiingoPriceSource(PriceSource):
    """Tiingo end-of-day price provider."""

    BASE_URL = "https://api.tiingo.com/tiingo/daily"

    def __init__(self, api_key: str | None = None):
        self._api_key = api_key or os.getenv("TIINGO_API_KEY")



    @property
    def name(self) -> str:
        return "tiingo"

    def _fetch_symbol(
        self,
        symbol: str,
        start: str,
        end_inclusive: str,
    ) -> list[dict]:
        """Download one symbol from the Tiingo EOD API."""

        if not self._api_key:
            raise DataSourceError(
                "Missing TIINGO_API_KEY"
            )

        params = urlencode({
            "startDate": start,
            "endDate": end_inclusive,
            "format": "json",
        })

        url = (
            f"{self.BASE_URL}/{quote(symbol, safe='')}"
            f"/prices?{params}"
        )

        request = Request(
            url,
            headers={
                "Authorization": f"Token {self._api_key}",
                "Accept": "application/json",
            },
        )

        try:
            with urlopen(request, timeout=30) as response:
                payload = json.load(response)

        except (HTTPError, URLError, TimeoutError) as exc:
            raise DataSourceError(
                f"Tiingo request failed for {symbol}"
            ) from exc

        except (ValueError, UnicodeDecodeError) as exc:
            raise DataSourceError(
                f"Invalid Tiingo JSON for {symbol}"
            ) from exc

        if not isinstance(payload, list):
            raise DataSourceError(
                f"Unexpected Tiingo response for {symbol}"
            )

        return payload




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
            or start_date != start_date.normalize()
            or end_date != end_date.normalize()
            or start_date >= end_date
        ):
            raise ValueError("Invalid date range")

        field = PriceField(field)


        column = {
            PriceField.CLOSE: "close",
            PriceField.ADJUSTED_CLOSE: "adjClose",
        }[field]

        # Tiingo's endDate is inclusive; our contract
        # requires an exclusive upper bound.
        last_date = end_date - timedelta(days=1)

        series_by_symbol = {}

        for symbol in symbols:

            records = self._fetch_symbol(
                symbol,
                start_date.strftime("%Y-%m-%d"),
                last_date.strftime("%Y-%m-%d"),
            )

            if not records:
                raise DataSourceError(
                    f"No Tiingo observations for {symbol}"
                )

            try:
                frame = pd.DataFrame(records)

                if (
                    "date" not in frame.columns
                    or column not in frame.columns
                ):
                    raise ValueError(
                        "Missing required Tiingo fields"
                    )

                dates = pd.to_datetime(
                    frame["date"],
                    utc=True,
                    errors="raise",
                ).dt.tz_convert(None).dt.normalize()

                values = pd.to_numeric(
                    frame[column],
                    errors="raise",
                )

                series = pd.Series(
                    values.to_numpy(),
                    index=pd.DatetimeIndex(dates),
                    name=symbol,
                )

                if series.index.has_duplicates:
                    raise ValueError("Duplicate Tiingo dates")

                series_by_symbol[symbol] = series.sort_index()

            except (TypeError, ValueError, KeyError) as exc:
                raise DataSourceError(
                    f"Invalid Tiingo data for {symbol}"
                ) from exc

        prices = pd.concat(
            series_by_symbol,
            axis=1,
        )

        return validate_prices(
            prices,
            tickers=symbols,
            start=start,
            end=end,
        )
