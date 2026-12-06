
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import pandas as pd

from quantmgmt.data.sources.base import (
    PriceField,
    PriceSource,
    normalize_tickers,
    validate_prices,
)


class CacheIntegrityError(RuntimeError):
    """Cached data or metadata is inconsistent."""



def _date(value: str) -> str:
    timestamp = pd.Timestamp(value)

    if (
        timestamp.tz is not None
        or timestamp != timestamp.normalize()
    ):
        raise ValueError("Dates must be timezone-naive days")

    return timestamp.strftime("%Y-%m-%d")



def _merge_intervals(
    intervals: list[list[str]],
) -> list[list[str]]:
    """Merge overlapping or adjacent half-open intervals."""

    result = []

    for start, end in sorted(intervals):
        if not result or start > result[-1][1]:
            result.append([start, end])
        else:
            result[-1][1] = max(result[-1][1], end)

    return result



  
def _uncovered(
    start: str,
    end: str,
    coverage: list[list[str]],
) -> list[list[str]]:
    """Find portions of [start, end) not in cached coverage."""

    missing = []
    cursor = start

    for covered_start, covered_end in _merge_intervals(coverage):
        if covered_end <= cursor:
            continue

        if covered_start >= end:
            break

        if covered_start > cursor:
            missing.append([
                cursor,
                min(covered_start, end),
            ])

        cursor = max(cursor, covered_end)

        if cursor >= end:
            break

    if cursor < end:
        missing.append([cursor, end])

    return missing


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_temp(directory: Path, suffix: str) -> Path:
    with tempfile.NamedTemporaryFile(
        dir=directory,
        prefix=".cache_",
        suffix=suffix,
        delete=False,
    ) as handle:
        return Path(handle.name)





class MarketDataCache:
    """
    Incremental cache for daily price-source adapters.

    Cache identity:
        source + price field + complete ticker set.

    Intervals:
        start inclusive, end exclusive.

    Historical observations are not automatically revised.
    Use force_refresh to retrieve previously covered data.
    """

    SCHEMA_VERSION = 1

    def __init__(
        self,
        cache_dir: str | Path = "data/cache/p4",
    ):
        self.cache_dir = Path(cache_dir)

    def _paths(
        self,
        source: PriceSource,
        tickers: list[str],
        field: PriceField,
    ) -> tuple[Path, Path]:

        identity = {
            "schema": self.SCHEMA_VERSION,
            "source": source.name,
            "tickers": sorted(tickers),
            "field": field.value,
            "frequency": "1d",
        }

        encoded = json.dumps(
            identity,
            sort_keys=True,
        ).encode("utf-8")

        digest = hashlib.sha256(encoded).hexdigest()[:20]

        return (
            self.cache_dir / f"{digest}.csv",
            self.cache_dir / f"{digest}.json",
        )



    def get_prices(
        self,
        source: PriceSource,
        tickers: Sequence[str],
        start: str,
        end: str,
        field: PriceField = PriceField.ADJUSTED_CLOSE,
        force_refresh: bool = False,
    ) -> pd.DataFrame:

        symbols = normalize_tickers(tickers)
        field = PriceField(field)

        start = _date(start)
        end = _date(end)

        if start >= end:
            raise ValueError("start must precede end")

        self.cache_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        data_path, metadata_path = self._paths(
            source,
            symbols,
            field,
        )

        identity = {
            "schema": self.SCHEMA_VERSION,
            "source": source.name,
            "tickers": sorted(symbols),
            "field": field.value,
            "frequency": "1d",
        }

        if data_path.exists() != metadata_path.exists():
            raise CacheIntegrityError(
                "Incomplete cache pair; invalidate it explicitly"
            )

        if data_path.exists():
            metadata = json.loads(
                metadata_path.read_text(encoding="utf-8")
            )

            for key, value in identity.items():
                if metadata.get(key) != value:
                    raise CacheIntegrityError(
                        f"Cache identity mismatch: {key}"
                    )

            if _sha256(data_path) != metadata.get("sha256"):
                raise CacheIntegrityError(
                    "Cached data checksum mismatch"
                )

            cached = pd.read_csv(
                data_path,
                index_col=0,
                parse_dates=True,
                dtype={
                    ticker: "float64"
                    for ticker in symbols
                },
            )


            coverage = metadata.get("coverage", [])

            if not isinstance(coverage, list):
                raise CacheIntegrityError(
                    "Invalid cache coverage metadata"
                )

            if not coverage:
                raise CacheIntegrityError(
                    "Empty coverage in existing cache"
                )
            

            for interval in coverage:
                if (
                    not isinstance(interval, list)
                    or len(interval) != 2
                    or _date(interval[0]) >= _date(interval[1])
                ):
                    raise CacheIntegrityError(
                        "Invalid cached interval"
                    )

            coverage = _merge_intervals(coverage)

            # Validate the complete cached dataset.
            cached = validate_prices(
                cached,
                symbols,
                min(item[0] for item in coverage),
                max(item[1] for item in coverage),
            )

        else:
            cached = pd.DataFrame(
                index=pd.DatetimeIndex([], name="Date"),
                columns=symbols,
                dtype=float,
            )
            coverage = []

        missing_intervals = (
            [[start, end]]
            if force_refresh
            else _uncovered(start, end, coverage)
        )


        if missing_intervals:
            new_parts = []

            # Download everything before changing the cache.
            for missing_start, missing_end in missing_intervals:
                part = source.get_prices(
                    tickers=symbols,
                    start=missing_start,
                    end=missing_end,
                    field=field,
                )

                part = validate_prices(
                    part,
                    symbols,
                    missing_start,
                    missing_end,
                )

                new_parts.append(part)

            combined = cached.copy()

            for part in new_parts:
                # Newly downloaded observations take precedence.
                combined = pd.concat([
                    combined.loc[
                        ~combined.index.isin(part.index)
                    ],
                    part,
                ])

            combined = combined.sort_index()
            combined.index.name = "Date"

            new_coverage = _merge_intervals(
                coverage + missing_intervals
            )

            combined = validate_prices(
                combined,
                symbols,
                min(item[0] for item in new_coverage),
                max(item[1] for item in new_coverage),
            )

            temporary_data = _write_temp(
                self.cache_dir, ".csv"
            )
            temporary_meta = _write_temp(
                self.cache_dir, ".json"
            )

            try:
                combined.to_csv(
                    temporary_data,
                    float_format="%.17g",
                )

                new_metadata = {
                    **identity,
                    "coverage": new_coverage,
                    "downloaded_at_utc": datetime.now(
                        timezone.utc
                    ).isoformat(),
                    "sha256": _sha256(temporary_data),
                }

                temporary_meta.write_text(
                    json.dumps(
                        new_metadata,
                        indent=2,
                        sort_keys=True,
                    ),
                    encoding="utf-8",
                )

                os.replace(temporary_data, data_path)
                os.replace(temporary_meta, metadata_path)

            finally:
                temporary_data.unlink(missing_ok=True)
                temporary_meta.unlink(missing_ok=True)

            cached = combined

        result = cached.loc[
            (cached.index >= start)
            & (cached.index < end)
        ].copy()

        return result.reindex(columns=symbols)



    def invalidate(
        self,
        source: PriceSource,
        tickers: Sequence[str],
        field: PriceField = PriceField.ADJUSTED_CLOSE,
    ) -> None:
        """Explicitly remove a cache entry."""

        symbols = normalize_tickers(tickers)

        data_path, metadata_path = self._paths(
            source,
            symbols,
            PriceField(field),
        )

        data_path.unlink(missing_ok=True)
        metadata_path.unlink(missing_ok=True)
