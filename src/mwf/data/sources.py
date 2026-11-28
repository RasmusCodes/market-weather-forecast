"""Registry of every dataset the lab uses, with licence class and publication rule.

licence classes
  open      public-domain or openly licensed statistics (US Treasury, EIA, SEC filings)
  academic  free for research with citation (Kenneth French data library)
  vendor    licensed data (WRDS: OptionMetrics, Cboe, CRSP/Compustat; Moody's via FRED)

demo rule (what may appear in the public repository and website)
  rows      row-level series may be published
  derived   only derived statistics (forecast scores, coverage, aggregates) may be published

Local inputs are found in the user's workspace (sibling research projects that
already hold these files); every open dataset also has a public fetcher, so a
fresh clone can rebuild the open parts. Vendor data cannot be fetched without
the user's own WRDS access; the applications that need it are then skipped and
the synthetic mode still runs.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
WORKSPACE = Path(os.environ.get("MWF_WORKSPACE", REPO.parent))
DATA = REPO / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"


@dataclass(frozen=True)
class Dataset:
    id: str
    title: str
    provider: str
    licence: str
    demo: str
    url: str
    citation: str
    local: tuple[str, ...] = field(default_factory=tuple)   # paths relative to WORKSPACE
    notes: str = ""


SOURCES: dict[str, Dataset] = {d.id: d for d in [
    Dataset("ff_daily", "Fama/French research factors, daily (Mkt-RF, RF)", "Kenneth R. French data library",
            "academic", "derived",
            "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_daily_CSV.zip",
            "Fama, E. F. and French, K. R., data library, Tuck School of Business",
            ("statarb/data/raw/french/F-F_Research_Data_Factors_daily_CSV.zip",),
            "Value-weighted US equity market (CRSP universe) minus one-month T-bill; percent per day."),
    Dataset("ust_par", "US Treasury daily par yield curve rates", "U.S. Department of the Treasury",
            "open", "rows",
            "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rates.csv/{year}/all?type=daily_treasury_yield_curve",
            "U.S. Department of the Treasury, Daily Treasury Par Yield Curve Rates",
            ("fixed-income-rv-engine/data/raw/ust", "cross-asset-rv-scanner/data/raw/treasury"),
            "Percent, bond-equivalent basis, 1990 onward."),
    Dataset("moodys", "Moody's seasoned Aaa and Baa corporate bond yields (DAAA, DBAA)", "Moody's via FRED",
            "vendor", "derived", "https://fred.stlouisfed.org/series/DBAA",
            "Moody's, retrieved from FRED, Federal Reserve Bank of St. Louis",
            ("cross-asset-rv-scanner/data/raw/fred",),
            "Daily from 1986 (Baa). Copyrighted by Moody's: only derived statistics are published."),
    Dataset("eia_spot", "EIA daily spot prices: Brent (RBRTE), Henry Hub natural gas (RNGWHHD)",
            "U.S. Energy Information Administration", "open", "rows",
            "https://www.eia.gov/dnav/pet/hist_xls/RBRTEd.xls",
            "U.S. Energy Information Administration, spot prices",
            ("cross-asset-rv-scanner/data/raw/eia",),
            "Brent used instead of WTI because WTI printed a negative price on 2020-04-20, which breaks log returns."),
    Dataset("cboe_vix", "Cboe VIX index, daily close", "Cboe via WRDS", "vendor", "derived",
            "https://www.cboe.com/tradable_products/vix/", "Cboe Global Markets, VIX index (WRDS)",
            ("cross-asset-volatility-desk/data/raw/cboe/vix_family.parquet",)),
    Dataset("om_spx", "OptionMetrics IvyDB: SPX prices, standardized options and volatility surface", "OptionMetrics via WRDS",
            "vendor", "derived", "https://wrds-www.wharton.upenn.edu/", "OptionMetrics IvyDB US (WRDS)",
            ("cross-asset-volatility-desk/data/raw/optionm",),
            "secid 108105 (S&P 500 index), 1996-01 to 2025-08."),
    Dataset("semis_panel", "Quarterly revenue panel of 49 US semiconductor companies (SEC XBRL)",
            "SEC EDGAR via RasmusCodes/earnings-engine", "open", "rows",
            "https://github.com/RasmusCodes/earnings-engine/blob/main/out/panel.csv",
            "SEC EDGAR XBRL filings; point-in-time panel built by the earnings-engine project",
            ("earnings-engine/out/panel.csv",),
            "Origins are the last close before each earnings release; guidance parsed from 8-K exhibits."),
    Dataset("compustat_sp", "Compustat annual fundamentals of S&P 500 members (CRSP-linked)", "S&P Compustat / CRSP via WRDS",
            "vendor", "derived", "https://wrds-www.wharton.upenn.edu/", "S&P Global Compustat and CRSP (WRDS)",
            ("statarb/data/processed_crsp/funda_linked.parquet", "statarb/data/processed_crsp/monthly.parquet"),
            "Point-in-time S&P 500 membership from CRSP; fiscal years 1962-2024."),
]}


def find_local(ds: Dataset) -> Path | None:
    for rel in ds.local:
        p = WORKSPACE / rel
        if p.exists():
            return p
    return None


def rel_to_workspace(p: Path) -> str:
    """Provenance paths never contain the local user directory."""
    try:
        return Path(p).resolve().relative_to(WORKSPACE.resolve()).as_posix()
    except ValueError:
        try:
            return "repo:" + Path(p).resolve().relative_to(REPO.resolve()).as_posix()
        except ValueError:
            return Path(p).name
