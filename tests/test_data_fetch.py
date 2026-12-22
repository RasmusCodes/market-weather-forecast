"""Download logic for the open datasets, tested offline (the network is replaced by a fake)."""
from __future__ import annotations

import datetime as dt

import pytest

from mwf.data import build as B


@pytest.fixture()
def fake_net(tmp_path, monkeypatch):
    calls = []

    def fake_fetch(url, dest):
        calls.append(url)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text("x")
        return dest

    monkeypatch.setattr(B, "RAW", tmp_path / "raw")
    monkeypatch.setattr(B, "find_local", lambda ds: None)       # a fresh clone: no sibling copies
    monkeypatch.setattr(B, "_fetch", fake_fetch)
    return calls


def test_every_open_dataset_has_a_download(fake_net):
    for ds, n_files in (("ff_daily", 1), ("eia_spot", 2), ("semis_panel", 1)):
        path, fetched = B.obtain(ds)
        assert len(fetched) == n_files and all(f["url"].startswith("https://") for f in fetched)
        assert path.exists()
    assert (B.RAW / "eia" / "RBRTEd.xls").exists() and (B.RAW / "eia" / "RNGWHHDd.xls").exists()
    assert any("earnings-engine/main/out/panel.csv" in u for u in fake_net)


def test_downloads_are_cached_unless_refresh(fake_net):
    B.obtain("eia_spot")
    n = len(fake_net)
    _, fetched = B.obtain("eia_spot")
    assert fetched == [] and len(fake_net) == n            # second call reuses data/raw
    _, fetched = B.obtain("eia_spot", refresh=True)
    assert len(fetched) == 2


def test_treasury_years_refresh_only_the_current_and_previous_year(fake_net):
    year = dt.date.today().year
    folder, fetched = B._fetch_treasury_years(range(year - 3, year + 1))
    assert len(fetched) == 4 and folder.name == "ust"
    _, fetched = B._fetch_treasury_years(range(year - 3, year + 1))
    assert [f["url"] for f in fetched] == [B.SOURCES["ust_par"].url.format(year=y) for y in (year - 1, year)]


def test_refresh_bypasses_local_copies(tmp_path, monkeypatch, fake_net):
    monkeypatch.setattr(B, "find_local", lambda ds: tmp_path)          # an older sibling copy exists
    path, fetched = B.obtain("eia_spot", refresh=True)
    assert len(fetched) == 2 and path == B.RAW / "eia"


def test_a_refused_download_names_its_url_and_writes_nothing(tmp_path, monkeypatch):
    """eia.gov answered HTTP 403 on 2026-12-19/20; the error must say which file, and no partial file may stay."""
    import io
    import urllib.error
    import urllib.request

    def refuse(req, timeout):
        raise urllib.error.HTTPError(req.full_url, 403, "Forbidden", {}, io.BytesIO(b"Access Denied"))

    monkeypatch.setattr(urllib.request, "urlopen", refuse)
    dest = tmp_path / "eia" / "RBRTEd.xls"
    with pytest.raises(B.DownloadError, match=r"HTTP 403 .*RBRTEd\.xls"):
        B._fetch("https://www.eia.gov/dnav/pet/hist_xls/RBRTEd.xls", dest)
    assert not dest.exists() and not dest.with_suffix(".xls.part").exists()


def test_a_failed_download_keeps_the_built_table_only_when_asked(tmp_path, monkeypatch):
    import json

    import pandas as pd

    monkeypatch.setattr(B, "PROCESSED", tmp_path)
    monkeypatch.setattr(B, "MANIFEST", tmp_path / "manifest.json")

    def refused(refresh=False):
        raise B.DownloadError("HTTP 403 (Forbidden) for https://www.eia.gov/dnav/pet/hist_xls/RBRTEd.xls")

    monkeypatch.setitem(B.BUILDERS, "commodities", refused)
    with pytest.raises(B.DownloadError):                       # nothing built before: nothing to fall back on
        B.build_all(["commodities"], refresh=True, keep_stale=True)
    pd.DataFrame({"date": pd.to_datetime(["2026-12-15"]), "brent": [83.33]}).to_parquet(tmp_path / "commodities.parquet")
    (tmp_path / "manifest.json").write_text(json.dumps(
        {"tables": {"commodities": {"built_at": "2026-12-17T10:56:01+00:00", "end": "2026-12-15"}}}))
    with pytest.raises(B.DownloadError):                       # the research build still stops
        B.build_all(["commodities"], refresh=True)
    status = B.build_all(["commodities"], refresh=True, keep_stale=True)["commodities"]
    assert status.startswith("stale:") and "HTTP 403" in status and "data through 2026-12-15" in status


def test_local_copies_win_and_licensed_data_is_never_downloaded(tmp_path, monkeypatch):
    monkeypatch.setattr(B, "find_local", lambda ds: tmp_path)
    monkeypatch.setattr(B, "_fetch", lambda url, dest: pytest.fail("must not download"))
    assert B.obtain("eia_spot") == (tmp_path, [])
    assert set(B.FETCH_URLS) == {"ff_daily", "eia_spot", "semis_panel"}
    for ds in ("moodys", "om_spx", "cboe_vix", "compustat_sp"):
        assert B.SOURCES[ds].licence == "vendor" and ds not in B.FETCH_URLS


def test_a_failed_download_does_not_stop_the_other_tables(tmp_path, monkeypatch):
    """A fresh clone since eia.gov's 2026-12-19 refusal: the semiconductor panel is still built, credit is not
    built from an older rates table, and the build ends with an error that names the failed tables."""
    import pandas as pd

    monkeypatch.setattr(B, "PROCESSED", tmp_path)
    monkeypatch.setattr(B, "MANIFEST", tmp_path / "manifest.json")
    pd.DataFrame({"date": pd.to_datetime(["2026-11-20"]), "UST10Y": [4.1]}).to_parquet(tmp_path / "rates.parquet")
    built = []

    def refused(url):
        def builder(refresh=False):
            raise B.DownloadError(f"HTTP 403 (Forbidden) for {url}")
        return builder

    def semis(refresh=False):
        built.append("semis")
        return pd.DataFrame({"x": [1, 2]})

    monkeypatch.setitem(B.BUILDERS, "rates", refused("https://home.treasury.gov/x.csv"))
    monkeypatch.setitem(B.BUILDERS, "commodities", refused("https://www.eia.gov/dnav/pet/hist_xls/RBRTEd.xls"))
    monkeypatch.setitem(B.BUILDERS, "semis", semis)
    with pytest.raises(B.DownloadError, match=r"rates, commodities: .*RBRTEd\.xls") as err:
        B.build_all(["rates", "credit", "commodities", "semis"])
    st = err.value.status
    assert built == ["semis"] and st["semis"] == "ok (2 rows)"
    assert st["rates"].startswith("failed: HTTP 403") and st["commodities"].startswith("failed: HTTP 403")
    assert st["credit"] == "skipped: the rates download failed"
