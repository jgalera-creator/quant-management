
from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

from quantmgmt.data.cache import MarketDataCache
from quantmgmt.data.sources.yahoo import YahooPriceSource
from quantmgmt.data.sources.tiingo import TiingoPriceSource


def check_provider(source):
    print(f"\n{'=' * 50}")
    print(f"PROVEEDOR: {source.name.upper()}")
    print(f"{'=' * 50}")

    # Temporary directory avoids modifying project data.
    with TemporaryDirectory() as temporary_dir:

        cache = MarketDataCache(
            cache_dir=Path(temporary_dir)
        )

        tickers = ["SPY"]

        with patch.object(
            source,
            "get_prices",
            wraps=source.get_prices,
        ) as download:

            # First request: download.
            first = cache.get_prices(
                source=source,
                tickers=tickers,
                start="2020-01-01",
                end="2020-02-01",
            )

            assert download.call_count == 1

            print("1. Primera descarga: OK")
            print("   Observaciones:", len(first))

            # Identical request: cache hit.
            second = cache.get_prices(
                source=source,
                tickers=tickers,
                start="2020-01-01",
                end="2020-02-01",
            )

            assert download.call_count == 1

            pd.testing.assert_frame_equal(
                first,
                second,
                check_freq=False,
            )

            print("2. Lectura desde caché: OK")

            # Extend range: only missing dates.
            extended = cache.get_prices(
                source=source,
                tickers=tickers,
                start="2020-01-01",
                end="2020-03-01",
            )

            assert download.call_count == 2

            last_call = download.call_args

            assert last_call.kwargs["start"] == "2020-02-01"
            assert last_call.kwargs["end"] == "2020-03-01"

            print("3. Actualización incremental: OK")
            print("   Observaciones totales:", len(extended))

            # Data already downloaded must remain unchanged.
            pd.testing.assert_frame_equal(
                first,
                extended.loc[first.index],
                check_freq=False,
            )

            # No out-of-range observations.
            assert extended.index.min() >= pd.Timestamp(
                "2020-01-01"
            )

            assert extended.index.max() < pd.Timestamp(
                "2020-03-01"
            )

            print("4. Integridad temporal: OK")

        # Validate cached files and metadata.
        cache_path = Path(temporary_dir)

        csv_files = list(cache_path.glob("*.csv"))
        json_files = list(cache_path.glob("*.json"))

        assert len(csv_files) == 1
        assert len(json_files) == 1

        metadata = json.loads(
            json_files[0].read_text(encoding="utf-8")
        )

        assert metadata["source"] == source.name
        assert metadata["field"] == "adjusted_close"

        assert metadata["coverage"] == [
            ["2020-01-01", "2020-03-01"]
        ]

        assert metadata["sha256"]
        assert metadata["downloaded_at_utc"]

        print("5. Metadatos de procedencia: OK")

    print(f"\n{source.name.upper()}: INTEGRACIÓN VALIDADA")


def main():
    check_provider(YahooPriceSource())

    if os.getenv("TIINGO_API_KEY"):
        check_provider(TiingoPriceSource())
    else:
        print(
            "\nTIINGO NO EVALUADO: falta TIINGO_API_KEY"
        )
        raise RuntimeError(
            "Configure TIINGO_API_KEY para validar ambas fuentes"
        )

    print("\nTODAS LAS INTEGRACIONES VALIDADAS")


if __name__ == "__main__":
    main()
