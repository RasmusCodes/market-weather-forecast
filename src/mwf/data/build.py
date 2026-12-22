"""Build data/processed/*.parquet from local inputs (or public fetchers), recording provenance.

Every processed table gets an entry in data/processed/manifest.json:
source ids, licence, input files (workspace-relative path, size, sha256),
build time, row count and date range. Nothing here invents or fills values:
missing days stay missing and are dropped by the feature builders.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import io
import json
import zipfile
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from .sources import PROCESSED, RAW, SOURCES, WORKSPACE, find_local, rel_to_workspace

MANIFEST = PROCESSED / "manifest.json"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()


def load_manifest() -> dict:
    if MANIFEST.exists():
        return json.loads(MANIFEST.read_text(encoding="utf-8"))
    return {"schema": "mwf.data.manifest/1", "tables": {}}


def record(table: str, df: pd.DataFrame, source_ids: list[str], inputs: list[Path], notes: str = "",
           date_col: str = "date", fetched: list[dict] | None = None) -> None:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    path = PROCESSED / f"{table}.parquet"
    df.to_parquet(path, index=False)
    man = load_manifest()
    d = pd.to_datetime(df[date_col]) if date_col in df else None
    files = []
    for p in inputs:
        p = Path(p)
        if p.is_dir():
            for q in sorted(p.rglob("*")):
                if q.is_file():
                    files.append({"path": rel_to_workspace(q), "bytes": q.stat().st_size, "sha256": sha256_file(q)})
        elif p.exists():
            files.append({"path": rel_to_workspace(p), "bytes": p.stat().st_size, "sha256": sha256_file(p)})
    man["tables"][table] = {
        "file": f"data/processed/{table}.parquet", "built_at": _now(), "rows": int(len(df)),
        "columns": list(map(str, df.columns)),
        "start": None if d is None else str(d.min().date()), "end": None if d is None else str(d.max().date()),
        "sources": [{"id": s, "licence": SOURCES[s].licence, "demo": SOURCES[s].demo, "provider": SOURCES[s].provider,
                     "citation": SOURCES[s].citation} for s in source_ids],
        "inputs": files, "sha256": sha256_file(path), "notes": notes,
        "fetched": fetched or [],      # downloads made for this build: [{url, retrieved_at}]; empty = local copies
    }
    MANIFEST.write_text(json.dumps(man, indent=1), encoding="utf-8")


# =================================================================================
# Parsers
# =================================================================================
def parse_french_daily(zip_path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(zip_path) as z:
        name = [n for n in z.namelist() if n.lower().endswith(".csv")][0]
        text = z.read(name).decode("latin-1")
    rows = []
    for line in text.splitlines():
        parts = [s.strip() for s in line.split(",")]
        if len(parts) >= 5 and len(parts[0]) == 8 and parts[0].isdigit():
            rows.append((parts[0], float(parts[1]), float(parts[4])))
    df = pd.DataFrame(rows, columns=["date", "mkt_rf", "rf"])
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d")
    df[["mkt_rf", "rf"]] /= 100.0
    return df


def parse_treasury_dir(folder: Path) -> pd.DataFrame:
    frames = []
    for f in sorted(folder.glob("daily_treasury_yield_curve_*.csv")):
        d = pd.read_csv(f)
        d["Date"] = pd.to_datetime(d["Date"], format="%m/%d/%Y")
        frames.append(d)
    df = pd.concat(frames, ignore_index=True).drop_duplicates("Date").sort_values("Date")
    out = pd.DataFrame({"date": df["Date"].values})
    for col, name in (("3 Mo", "ust3m"), ("2 Yr", "ust2y"), ("10 Yr", "ust10y")):
        out[name] = pd.to_numeric(df[col], errors="coerce").values
    return out.reset_index(drop=True)


def parse_fred_csv(path: Path) -> pd.Series:
    d = pd.read_csv(path)
    s = pd.to_numeric(d.iloc[:, 1], errors="coerce")
    s.index = pd.to_datetime(d.iloc[:, 0])
    return s.dropna()


def parse_eia_xls(path: Path) -> pd.Series:
    import xlrd
    book = xlrd.open_workbook(str(path))
    sh = book.sheet_by_name("Data 1")
    dates, vals = [], []
    for i in range(3, sh.nrows):
        a, b = sh.row_values(i)[:2]
        if isinstance(a, float) and isinstance(b, float):
            dates.append(xlrd.xldate_as_datetime(a, book.datemode))
            vals.append(b)
    return pd.Series(vals, index=pd.DatetimeIndex(dates)).sort_index()


# =================================================================================
# Table builders
# =================================================================================
def build_equity(refresh: bool = False) -> pd.DataFrame:
    src, fetched = obtain("ff_daily", refresh)
    df = parse_french_daily(src)
    df["mkt_log"] = np.log1p(df["mkt_rf"] + df["rf"])
    df["ex_log"] = df["mkt_log"] - np.log1p(df["rf"])
    record("equity_market", df, ["ff_daily"], [src],
           "ex_log = log(1 + Mkt) - log(1 + RF): daily log excess return of the US equity market.", fetched=fetched)
    return df


def build_rates(refresh: bool = False) -> pd.DataFrame:
    # refresh: skip any sibling copy; the yearly files then come from data/raw/ust, where the current and previous
    # year are always re-downloaded and finished years are reused (Treasury does not revise them)
    src = None if refresh else find_local(SOURCES["ust_par"])
    fetched: list[dict] = []
    if src is None:
        src, fetched = _fetch_treasury_years(range(1990, dt.date.today().year + 1))
    df = parse_treasury_dir(src)
    record("rates", df, ["ust_par"], [src], "Par yields in percent; 2-year from 1990-01, 3-month and 10-year from 1990-01.",
           fetched=fetched)
    return df


def build_credit(rates: pd.DataFrame) -> pd.DataFrame:
    src = find_local(SOURCES["moodys"])
    if src is None and (RAW / "fred" / "DBAA.csv").exists() and (RAW / "fred" / "DAAA.csv").exists():
        src = RAW / "fred"                 # user-supplied FRED downloads (Moody's copyright: never fetched here)
    if src is None:
        raise FileNotFoundError("Moody's series not found: save FRED's DBAA.csv and DAAA.csv in data/raw/fred/ "
                                "(see docs/DATA.md)")
    baa = parse_fred_csv(src / "DBAA.csv").rename("baa")
    aaa = parse_fred_csv(src / "DAAA.csv").rename("aaa")
    r = rates.set_index("date")["ust10y"].dropna()
    df = pd.concat([baa, aaa, r.rename("ust10y")], axis=1, join="inner").dropna()
    df["baa10y"] = df["baa"] - df["ust10y"]
    df["baa_aaa"] = df["baa"] - df["aaa"]
    df = df.reset_index().rename(columns={"index": "date"})
    record("credit", df, ["moodys", "ust_par"], [src / "DBAA.csv", src / "DAAA.csv"],
           "baa10y = Moody's Baa yield minus the 10-year Treasury par yield (percent), same day.")
    return df


def build_commodities(refresh: bool = False) -> pd.DataFrame:
    src, fetched = obtain("eia_spot", refresh)          # a folder holding RBRTEd.xls and RNGWHHDd.xls
    brent = parse_eia_xls(src / "RBRTEd.xls").rename("brent")
    hh = parse_eia_xls(src / "RNGWHHDd.xls").rename("henry_hub")
    df = pd.concat([brent, hh], axis=1).reset_index().rename(columns={"index": "date"})
    record("commodities", df, ["eia_spot"], [src / "RBRTEd.xls", src / "RNGWHHDd.xls"],
           "Dollars per barrel (Brent) and per MMBtu (Henry Hub); days without a print are missing, not filled.",
           fetched=fetched)
    return df


def build_spx() -> tuple[pd.DataFrame, pd.DataFrame]:
    import duckdb
    om = find_local(SOURCES["om_spx"])
    if om is None:
        raise FileNotFoundError("OptionMetrics files not found (licensed; WRDS)")
    g = lambda sub: (om / sub).as_posix() + "/*.parquet"  # noqa: E731
    con = duckdb.connect()
    px = con.execute(f"""select date, close, "return" as ret_simple from read_parquet('{g("secprd")}')
                         where secid = 108105 order by date""").df()
    atm = con.execute(f"""select date, avg(impl_volatility) as iv30_atm, avg(forward_price) as fwd30
                          from read_parquet('{g("stdopd_panel")}') where secid = 108105 and days = 30
                          and impl_volatility > 0 group by date order by date""").df()
    smile = con.execute(f"""select date, delta, cp_flag, impl_volatility, impl_strike, impl_premium
                            from read_parquet('{g("vsurfd_panel")}') where secid = 108105 and days = 30
                            and impl_volatility > 0 order by date, delta""").df()
    vix_path = find_local(SOURCES["cboe_vix"])
    vix = pd.read_parquet(vix_path)[["date", "vix"]] if vix_path is not None else pd.DataFrame(columns=["date", "vix"])
    for d in (px, atm, smile, vix):
        d["date"] = pd.to_datetime(d["date"])
    daily = px.merge(atm, on="date", how="left").merge(vix, on="date", how="left")
    daily["ret_log"] = np.log1p(daily["ret_simple"])
    inputs = [om / "secprd", om / "stdopd_panel", om / "vsurfd_panel"] + ([vix_path] if vix_path else [])
    record("spx_daily", daily, ["om_spx", "cboe_vix"], inputs[:1] + ([vix_path] if vix_path else []),
           "S&P 500 close and total-return-free index return (OptionMetrics secprd), 30-day ATM implied vol "
           "(stdopd, mean of call and put), 30-day forward, VIX close.")
    record("spx_smile30", smile, ["om_spx"], [],
           "OptionMetrics volatility surface, 30-day maturity, deltas +-10..+-50 (calls positive).")
    return daily, smile


def build_semis(refresh: bool = False) -> pd.DataFrame:
    src, fetched = obtain("semis_panel", refresh)
    p = pd.read_csv(src)
    keep = ["ticker", "period_end", "fiscal_qtr", "origin_utc", "release_utc", "subindustry", "rev_t", "rev_l1", "eligible",
            "log_rev_l1", "g_seq1", "g_seq2", "g_seq3", "g_yoy1", "g_yoy2", "seas_g1", "seas_g_avg", "g_mean4", "g_mean8",
            "g_std8", "days_ratio", "inv_to_rev_chg", "has_guid", "guid_mid", "guid_g", "guid_width", "guid_is_point",
            "y_rev"]
    p = p[keep].copy()
    p["date"] = pd.to_datetime(p["origin_utc"], utc=True).dt.tz_convert(None)
    record("semis", p, ["semis_panel"], [src], "y_rev = log(first-reported revenue_t / revenue_{t-1}); "
           "origin = last close before the release; guid_g = log(guidance midpoint / revenue_{t-1}).", fetched=fetched)
    return p


def build_compustat() -> pd.DataFrame:
    fsrc = WORKSPACE / SOURCES["compustat_sp"].local[0]
    msrc = WORKSPACE / SOURCES["compustat_sp"].local[1]
    if not (fsrc.exists() and msrc.exists()):
        raise FileNotFoundError("Compustat/CRSP files not found (licensed; WRDS)")
    f = pd.read_parquet(fsrc, columns=["gvkey", "datadate", "fyear", "ib", "at", "sale", "permno"])
    m = pd.read_parquet(msrc)
    f["datadate"] = pd.to_datetime(f["datadate"])
    f = f.dropna(subset=["ib", "at", "fyear"])
    f = f[f["at"] > 0].sort_values(["gvkey", "fyear"]).drop_duplicates(["gvkey", "fyear"], keep="last")
    f["roa"] = (f["ib"] / f["at"]).clip(-1.0, 1.0)
    grp = f.groupby("gvkey")
    for k in (1, 2):
        lagged = grp[["fyear", "roa", "sale"]].shift(k)
        ok = (f["fyear"] - lagged["fyear"]) == k
        f[f"roa_l{k}"] = np.where(ok, lagged["roa"], np.nan)
        if k == 1:
            f["sale_l1"] = np.where(ok, lagged["sale"], np.nan)
    lead = grp[["fyear", "roa", "datadate"]].shift(-1)
    okf = (lead["fyear"] - f["fyear"]) == 1
    f["roa_next"] = np.where(okf, lead["roa"], np.nan)
    f["datadate_next"] = lead["datadate"].where(okf)
    f["d_roa"] = f["roa"] - f["roa_l1"]
    f["log_at"] = np.log(f["at"])
    with np.errstate(divide="ignore", invalid="ignore"):
        f["sales_growth"] = np.log(f["sale"] / f["sale_l1"]).clip(-2, 2)
    # point-in-time S&P 500 membership in the fiscal year-end month (no survivorship filter)
    mm = m[["permno", "date", "member"]].copy()
    mm["ym"] = pd.to_datetime(mm["date"]).dt.to_period("M")
    f["ym"] = f["datadate"].dt.to_period("M")
    f = f.merge(mm[["permno", "ym", "member"]], on=["permno", "ym"], how="left")
    f = f[f["member"] == True].drop(columns=["member", "ym"])  # noqa: E712
    f = f.rename(columns={"datadate": "date"})
    record("compustat_roa", f, ["compustat_sp"], [fsrc, msrc],
           "roa = ib/at clipped to [-1, 1]; members = S&P 500 constituents in the fiscal year-end month (CRSP).")
    return f


# =================================================================================
# Public downloads (used only when no local copy exists; cached in data/raw)
# =================================================================================
# (url, path under data/raw) for every OPEN dataset; licensed data (Moody's, OptionMetrics, Cboe,
# Compustat/CRSP) is never downloaded here - it needs the user's own licence and local copies.
FETCH_URLS: dict[str, list[tuple[str, str]]] = {
    "ff_daily": [("https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_daily_CSV.zip",
                  "french/F-F_Research_Data_Factors_daily_CSV.zip")],
    "eia_spot": [("https://www.eia.gov/dnav/pet/hist_xls/RBRTEd.xls", "eia/RBRTEd.xls"),
                 ("https://www.eia.gov/dnav/ng/hist_xls/RNGWHHDd.xls", "eia/RNGWHHDd.xls")],
    "semis_panel": [("https://raw.githubusercontent.com/RasmusCodes/earnings-engine/main/out/panel.csv", "semis/panel.csv")],
}
USER_AGENT = "market-weather-forecast research client"


class DownloadError(OSError):
    """A public download failed: refused (HTTP error), unreachable or timed out. The message names the URL."""


def _fetch(url: str, dest: Path) -> Path:
    import http.client
    import urllib.error
    import urllib.request
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            data = r.read()
    except urllib.error.HTTPError as e:
        raise DownloadError(f"HTTP {e.code} ({e.reason}) for {url}") from e
    except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException) as e:
        raise DownloadError(f"{type(e).__name__} ({e}) for {url}") from e
    if not data:
        raise DownloadError(f"empty response from {url}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(data)
    tmp.replace(dest)                      # atomic: a failed download never leaves a truncated file
    return dest


def obtain(ds_id: str, refresh: bool = False) -> tuple[Path, list[dict]]:
    """Local sibling copy if one exists; else the cached download in data/raw; else download now.
    refresh=True always downloads (ignoring local copies, which may be older).

    Returns (path, fetched): path is the file, or the folder for multi-file sources; `fetched` lists
    the downloads made by this call (empty when nothing was downloaded).
    """
    local = None if refresh else find_local(SOURCES[ds_id])
    if local is not None:
        return local, []
    fetched, paths = [], []
    for url, rel in FETCH_URLS[ds_id]:
        dest = RAW / rel
        if refresh or not dest.exists():
            _fetch(url, dest)
            fetched.append({"url": url, "retrieved_at": _now()})
        paths.append(dest)
    return (paths[0] if len(paths) == 1 else paths[0].parent), fetched


def _fetch_treasury_years(years, refresh: bool = False) -> tuple[Path, list[dict]]:
    """One CSV per calendar year; the current year (it grows daily) and the previous one (its last days may have
    arrived after the cached copy was taken) are always re-downloaded."""
    folder = RAW / "ust"
    this_year = dt.date.today().year
    fetched = []
    for y in years:
        dest = folder / f"daily_treasury_yield_curve_{y}.csv"
        if refresh or y >= this_year - 1 or not dest.exists():
            url = SOURCES["ust_par"].url.format(year=y)
            _fetch(url, dest)
            fetched.append({"url": url, "retrieved_at": _now()})
    return folder, fetched


BUILDERS: dict[str, Callable] = {
    "equity": build_equity, "rates": build_rates, "commodities": build_commodities,
    "spx": build_spx, "semis": build_semis, "compustat": build_compustat,
}
REFRESHABLE = {"equity", "rates", "commodities", "semis"}
TABLES = {"equity": "equity_market", "rates": "rates", "credit": "credit", "commodities": "commodities",
          "spx": "spx_daily", "semis": "semis", "compustat": "compustat_roa"}     # builder -> processed table


def build_all(only: list[str] | None = None, refresh: bool = False, keep_stale: bool = False) -> dict:
    """Build every table it can. Open data is downloaded when no local copy exists (refresh=True re-downloads);
    tables that need licensed data are reported as skipped.

    keep_stale=True (the live job): when a download fails and the table was built before, that table is kept and
    reported as 'stale: ...' instead of stopping the build. Without it a failed download is reported as
    'failed: ...', the other tables are still built, and a DownloadError naming the failed tables is raised at the
    end (its `status` attribute holds every table's status), so the build still fails visibly."""
    status, failed = {}, []
    rates = None
    order = ["equity", "rates", "credit", "commodities", "spx", "semis", "compustat"]
    for name in order:
        if only and name not in only:
            continue
        try:
            if name == "credit":
                if "rates" in failed:           # not from an older rates table nobody asked for
                    status[name] = "skipped: the rates download failed"
                    continue
                if rates is None:
                    rates = pd.read_parquet(PROCESSED / "rates.parquet")
                out = build_credit(rates)
            else:
                out = BUILDERS[name](refresh=refresh) if name in REFRESHABLE else BUILDERS[name]()
                if name == "rates":
                    rates = out
            n = len(out[0]) if isinstance(out, tuple) else len(out)
            status[name] = f"ok ({n} rows)"
        except FileNotFoundError as e:
            status[name] = f"skipped: {e}"
        except DownloadError as e:
            old = load_manifest()["tables"].get(TABLES[name])
            if keep_stale and old and (PROCESSED / f"{TABLES[name]}.parquet").exists():
                status[name] = (f"stale: download failed, {e}; kept the table built {old.get('built_at')} "
                                f"(data through {old.get('end')})")
            else:                       # one refused source (eia.gov since 2026-12-19) must not stop the others
                status[name] = f"failed: {e}"
                failed.append(name)
    if failed:
        err = DownloadError(f"download failed for {', '.join(failed)}: "
                            + "; ".join(status[n].removeprefix("failed: ") for n in failed))
        err.status = status
        raise err
    return status


def load(table: str) -> pd.DataFrame:
    p = PROCESSED / f"{table}.parquet"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: run `python scripts/build_data.py`")
    df = pd.read_parquet(p)
    if "date" in df:
        df["date"] = pd.to_datetime(df["date"])
    return df


def available(table: str) -> bool:
    return (PROCESSED / f"{table}.parquet").exists()
