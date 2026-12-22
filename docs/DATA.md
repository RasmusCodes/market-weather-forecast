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

## Reproducing from a fresh clone

A fresh clone has no data. `python scripts/build_data.py` (or `mwf data`) looks for a local copy first,
then for a cached download in `data/raw/`, and otherwise downloads the open sources itself:

| Table | Downloaded from | Files |
|---|---|---|
| `equity_market` | Kenneth French data library | `F-F_Research_Data_Factors_daily_CSV.zip` |
| `rates` | home.treasury.gov, one CSV per year 1990 onward (the current and previous years are always downloaded again) | 37 CSVs |
| `commodities` | eia.gov history spreadsheets | `RBRTEd.xls`, `RNGWHHDd.xls` |
| `semis` | the public [earnings-engine](https://github.com/RasmusCodes/earnings-engine) repository | `out/panel.csv` |

`--refresh` ignores local copies and cached files and downloads everything again. Every download is
listed in the manifest (`fetched`: URL and time). Checked on 2026-12-07 from a copy of the repository
with no local data: all four tables built, and on every date they share with the copies used for the
published results the values are identical (zero difference); the downloads only add the days since
(rates and commodities to early December 2026).

**Newer data do not change the holdout.** The test stage ends at the data end dates of the
registration (`REGISTERED_DATA_END` in `src/mwf/walkforward.py`: equity 2026-09-30, Treasury 2026-11-20,
credit 2026-11-19, Brent and Henry Hub 2026-11-17, S&P 500 2025-08-29; the semiconductor panel at its last
registered origin, 2026-11-10). On 2026-12-14, with rates refreshed to 2026-12-11 and commodities to
2026-12-08, re-running the published 21-day Henry Hub and 10-year Treasury tasks reproduced all
5,589 stored forecasts of each exactly; without the pin each would have gained three holdout weeks.
Observations after those dates are used only by the live ledger.

## Live data

`mwf live` downloads the current Treasury and EIA files on every run (`--no-refresh` uses what is
on disk), then forecasts from the newest complete week. Treasury yields are published the same day;
EIA spot prices arrive several days late, so their forecasts are usually made after the target window
has started and are flagged `strictly_live = false` and scored separately (see
[API.md](API.md#live-ledger-row-resultsliveforecastscsv)). Equity (Kenneth French) data are monthly
releases and are not forecast live.

A failed download does not stop `mwf live`: that series keeps the table built before and is reported as
stale, so nothing new is forecast from it until fresh data arrive (and after 14 days it is skipped); the
weekend job names stale tables in its log, status file and commit message. Since 2026-12-19 eia.gov
refuses script downloads of its spreadsheets (HTTP 403, [EXPERIMENT_LOG](EXPERIMENT_LOG.md) 22), so
until the EIA source is settled a fresh clone cannot download the `commodities` table either.
`build_data.py` still builds every other table, then exits with an error naming the failed download (a
failed rates download also skips `credit` rather than building it from an older rates table).

Licensed data are never downloaded by this project:

* **Credit (Moody's via FRED):** save FRED's `DBAA.csv` and `DAAA.csv`
  (https://fred.stlouisfed.org/series/DBAA, .../DAAA, "Download CSV") in `data/raw/fred/`.
* **OptionMetrics, Cboe VIX, Compustat and CRSP:** need a WRDS subscription; the loaders read extracts
  at the paths listed in `src/mwf/data/sources.py`, relative to `MWF_WORKSPACE` (default: the folder
  that contains this repository).

Without them, `build_data.py` reports those tables as skipped and the walk-forward runs skip the credit,
S&P 500 options and ROA tasks; equity, rates, commodities and revenue growth run in full. `mwf demo` runs
the whole machinery on synthetic series with known parameters, and the test suite needs no data at all.
