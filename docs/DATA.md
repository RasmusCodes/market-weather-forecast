# Data

Every dataset is registered in [`src/mwf/data/sources.py`](../src/mwf/data/sources.py) with its
licence class and publication rule; `python scripts/build_data.py` (or `mwf data`) builds
`data/processed/*.parquet` and a provenance manifest (`data/processed/manifest.json`: source ids,
input files with size and SHA-256, build time, rows, date range). Nothing is invented or filled:
missing days stay missing.

| Table | Source | Licence | Published in the repo / terminal | Coverage used |
|---|---|---|---|---|
| `equity_market` | Kenneth R. French data library, daily Mkt-RF and RF | academic (free, cite) | derived aggregates only (weekly 21-day volatility, 21-day sums at forecast origins) | 1926-07 to 2026-09 |
| `rates` | US Treasury daily par yield curve (3m, 2y, 10y) | open (public domain) | rows | 1990-01 to 2026-11 |
| `credit` | Moody's seasoned Baa/Aaa yields via FRED (DBAA, DAAA) minus Treasury 10y | vendor (Moody's copyright) | derived statistics only | 1990-01 to 2026-11 |
| `commodities` | EIA daily spot: Brent (RBRTE), Henry Hub (RNGWHHD) | open (public domain) | rows | Brent 2007-01, Henry Hub 2008-01 to 2026-11 |
| `spx_daily`, `spx_smile30` | OptionMetrics IvyDB (SPX secid 108105: prices, 30-day standardized options, volatility surface) and Cboe VIX, via WRDS | vendor | derived statistics only | 1996-01 to 2025-08 |
| `semis` | 49 US semiconductor companies, quarterly revenue and parsed guidance from SEC filings (built by [earnings-engine](https://github.com/RasmusCodes/earnings-engine)) | open (SEC filings) | rows | 2009 to 2026-11 |
| `compustat_roa` | Compustat annual fundamentals of S&P 500 members with point-in-time CRSP membership, via WRDS | vendor | derived statistics only | fiscal years 1962-2024 |

## Choices that change results (all deliberate, all documented)

* **Commodity sample starts.** EIA's Henry Hub file has only 58-194 prices a year before 2008 and Brent
  127-230 a year in 1994-2006; a "one-day change" across such holes is really a multi-day change, so each
  series starts on 1 January after its last thinly covered year (`features.clean_start`, < 230 prices).
  Brent is used instead of WTI because WTI printed -$37.63 on 2020-04-20, which breaks log returns.
* **Credit spread** = Baa yield minus the 10-year Treasury par yield on the same day (as FRED's BAA10Y).
* **S&P 500 returns** are price-index returns (no dividends) from OptionMetrics, matching the option data.
* **ROA** = income before extraordinary items / total assets, clipped to [-1, 1]; S&P 500 members in the
  fiscal year-end month (no survivorship filter); the next year's ROA is the target.
* **Revenue growth** = log(first-reported revenue / previous quarter); the forecast origin is the last
  close before the earnings release; guidance growth = log(guidance midpoint / previous quarter).

## Point-in-time discipline

* Forecast origins are weekly (last trading day of each week). Targets cover days t+1..t+h only.
* Training pairs end at t - h; features are rolling statistics up to and including day t.
* Panels: semiconductor training rows must have been released before the quarter's first origin;
  ROA training rows are fiscal years ending at least one calendar year before the forecast year.
* `tests/test_walkforward.py` perturbs the future and checks that no earlier forecast of any model moves.

## Reproducing without licensed data

A fresh clone has no data. `python scripts/build_data.py` fetches the open sources (Treasury by year,
the French daily file, EIA spreadsheets) when no local copy exists; the vendor tables are then skipped
and the tasks that need them are not run. `mwf demo` runs the full machinery on synthetic series with
known parameters, and the test suite needs no data at all.
