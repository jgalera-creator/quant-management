
from __future__ import annotations

import pandas as pd

from quantmgmt.data.sources.yahoo import YahooPriceSource
from quantmgmt.data.sources.base import PriceField


TICKERS = [
    "SPY", "IWM", "EFA", "EEM",
    "TLT", "IEF", "LQD", "HYG",
    "GLD", "DBC", "VNQ", "TIP",
    "XLB", "XLE", "XLF", "XLI",
    "XLK", "XLP", "XLU", "XLV", "XLY",
    "EWA", "EWC", "EWG", "EWH",
    "EWJ", "EWT", "EWW", "EWZ",
    "EWS", "EZA", "EWI", "EWP",
]

START = "2008-01-01"
END = "2026-11-03"
CUTOFF = pd.Timestamp("2010-01-01")

source = YahooPriceSource()

rows = []
all_prices = {}

# Small batches make it easier to isolate failures.
BATCH_SIZE = 6

for start_idx in range(0, len(TICKERS), BATCH_SIZE):

    batch = TICKERS[start_idx:start_idx + BATCH_SIZE]

    print(f"\nDescargando: {', '.join(batch)}")

    try:
        prices = source.get_prices(
            tickers=batch,
            start=START,
            end=END,
            field=PriceField.ADJUSTED_CLOSE,
        )

        for ticker in batch:
            all_prices[ticker] = prices[ticker]

    except Exception as exc:
        print(f"Error en lote {batch}: {exc}")

        # Retry individually to identify failures.
        for ticker in batch:
            try:
                single = source.get_prices(
                    tickers=[ticker],
                    start=START,
                    end=END,
                    field=PriceField.ADJUSTED_CLOSE,
                )

                all_prices[ticker] = single[ticker]

            except Exception as individual_exc:
                print(
                    f"  {ticker}: {individual_exc}"
                )

for ticker in TICKERS:

    series = all_prices.get(ticker)

    if series is None:
        rows.append({
            "ETF": ticker,
            "First Date": pd.NaT,
            "Last Date": pd.NaT,
            "Observations": 0,
            "Available Before 2010": False,
            "Status": "DOWNLOAD FAILED",
        })
        continue

    valid = series.dropna()

    if valid.empty:
        first_date = pd.NaT
        last_date = pd.NaT
        status = "NO DATA"
        available = False
    else:
        first_date = valid.index.min()
        last_date = valid.index.max()

        available = first_date < CUTOFF

        status = (
            "OK"
            if available
            else "INSUFFICIENT HISTORY"
        )

    rows.append({
        "ETF": ticker,
        "First Date": first_date,
        "Last Date": last_date,
        "Observations": len(valid),
        "Available Before 2010": available,
        "Status": status,
    })

report = pd.DataFrame(rows)

print("\n=== COBERTURA DEL UNIVERSO ===")
print(report.to_string(index=False))

print("\n=== RESUMEN ===")
print("Activos solicitados:", len(TICKERS))
print("Activos con descarga:", len(all_prices))
print("Activos anteriores a 2010:",
      int(report["Available Before 2010"].sum()))

print("\n=== PROBLEMAS ===")
print(
    report.loc[
        report["Status"] != "OK"
    ].to_string(index=False)
)

# Align by date without filling missing values.
prices_panel = pd.concat(
    all_prices,
    axis=1,
).reindex(columns=[
    t for t in TICKERS if t in all_prices
])

prices_panel.index.name = "Date"

print("\n=== CALIDAD DEL PANEL ===")
print("Dimensiones:", prices_panel.shape)
print("Primer día:", prices_panel.index.min())
print("Último día:", prices_panel.index.max())

missing_2010 = prices_panel.loc[
    "2010-01-01":
].isna().sum().sort_values(ascending=False)

print("\nAusencias desde 2010:")
print(missing_2010.to_string())

print("\nDiagnóstico finalizado.")
