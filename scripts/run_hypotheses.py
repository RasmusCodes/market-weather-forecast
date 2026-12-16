"""Apply the pre-registered holdout tests (docs/PREREGISTRATION.md) and write the results.

Outputs: results/hypotheses/holdout_results.json and reports/HOLDOUT_RESULTS.md (generated).
"""
from __future__ import annotations

import datetime as dt
import json
import math

import numpy as np
import pandas as pd

from mwf import stats as S
from mwf.evaluate import add_conformal, common_origins, dm_lags, load_runs
from mwf.features import load_series, weekly_origins
from mwf.panel_eval import conformal_panel, load_panel
from mwf.research.sizing import run_sizing
from mwf.research.stress import early_warning, event_study, onsets, uncertainty_series, weekly_market_state
from mwf.walkforward import REGISTERED_DATA_END, RESULTS

REPO = RESULTS.parent
PRE = json.loads((RESULTS / "preregistration.json").read_text(encoding="utf-8"))
BENCH = PRE["benchmarks_best_simple"]


SKIPPED = "skipped: inputs not available (licensed data needs local copies, see docs/DATA.md)"


def has_runs(stages, task) -> bool:
    return all((RESULTS / "runs" / s / f"{task}.parquet").exists() for s in stages)


def has_panel(app: str) -> bool:
    return has_runs(("dev", "test"), f"panel__{app}")


def one_sided(stat: float, p2: float) -> float:
    if not np.isfinite(stat):
        return float("nan")
    return p2 / 2 if stat < 0 else 1 - p2 / 2


def task_frame(stage: str, task: str) -> pd.DataFrame:
    runs = load_runs(stage)
    df = runs[task]
    earlier = [load_runs("dev").get(task)] if stage == "test" else []
    conf = add_conformal([e for e in earlier if e is not None] + [df])
    frames = [df]
    if not conf.empty:
        frames.append(conf[conf["origin"].isin(df["origin"].unique())])
    rp = RESULTS / "runs" / stage / f"rnd__{task}.parquet"
    if rp.exists():
        frames.append(pd.read_parquet(rp))
    return pd.concat(frames, ignore_index=True)


def pair_test(df: pd.DataFrame, a: str, b: str) -> dict:
    models = sorted(df["model"].unique())
    d = common_origins(df, models)
    h = int(df["h"].iloc[0])
    piv = d.pivot_table(index="origin", columns="model", values="crps")
    r = S.diebold_mariano(piv[a].to_numpy(), piv[b].to_numpy(), h=dm_lags(h) + 1, lags=dm_lags(h))
    return {"a": a, "b": b, "crps_a": float(piv[a].mean()), "crps_b": float(piv[b].mean()),
            "skill": 1 - float(piv[a].mean()) / float(piv[b].mean()), "dm": r["stat"], "p_two": r["pvalue"],
            "p_a_better": one_sided(r["stat"], r["pvalue"]), "n": r["n"]}


def panel_pair(app: str, stage: str, a: str, b: str, guided: bool = False) -> dict:
    frames = [load_panel("dev", app), load_panel(stage, app)]
    cur = frames[-1]
    extra = [conformal_panel(frames, "gp", "gp+cp")]
    if app == "semis":
        extra.append(conformal_panel(frames, "guidance", "guidance+cp"))
    extra = [e[e["period"].isin(cur["period"].unique())] for e in extra if not e.empty]
    df = pd.concat([cur] + extra, ignore_index=True)
    if guided:
        df = df[df["guid_ok"] == True]  # noqa: E712
    d = df[df["model"].isin([a, b]) & df["crps"].notna()].copy()
    d["key"] = d["period"].astype(str) + "|" + d["firm"].astype(str)
    cnt = d.groupby("key")["model"].nunique()
    d = d[d["key"].isin(cnt.index[cnt == 2])]
    per = d.pivot_table(index="period", columns="model", values="crps", aggfunc="mean")
    r = S.diebold_mariano(per[a].to_numpy(), per[b].to_numpy(), h=2, lags=1)
    return {"a": a, "b": b, "crps_a": float(d.loc[d.model == a, "crps"].mean()), "crps_b": float(d.loc[d.model == b, "crps"].mean()),
            "skill": 1 - float(d.loc[d.model == a, "crps"].mean()) / float(d.loc[d.model == b, "crps"].mean()),
            "dm": r["stat"], "p_two": r["pvalue"], "p_a_better": one_sided(r["stat"], r["pvalue"]),
            "n_rows": int(len(d) / 2), "n_periods": int(per.shape[0])}


def h1(stage: str) -> pd.DataFrame:
    rows = []
    for task in sorted(load_runs(stage)):
        df = task_frame(stage, task)
        bench = BENCH.get(task, "garch")
        r = pair_test(df, "gp", bench)
        r.update({"task": task, "family": stage})
        rb = pair_test(df, "gp", "blr")
        r.update({"blr_crps": rb["crps_b"], "gp_vs_blr_skill": rb["skill"], "gp_vs_blr_dm": rb["dm"], "gp_vs_blr_p": rb["p_two"]})
        rows.append(r)
    if stage == "test":
        for app in ("semis", "roa"):
            if not has_panel(app):
                continue
            r = panel_pair(app, stage, "gp", BENCH[app])
            r.update({"task": f"panel:{app}", "family": stage})
            rb = panel_pair(app, stage, "gp", "blr")
            r.update({"blr_crps": rb["crps_b"], "gp_vs_blr_skill": rb["skill"], "gp_vs_blr_dm": rb["dm"], "gp_vs_blr_p": rb["p_two"]})
            rows.append(r)
    t = pd.DataFrame(rows)
    t["p_holm"] = S.holm(t["p_a_better"].to_numpy())
    t["win"] = t["p_holm"] < 0.05
    t["gp_vs_blr_p_holm"] = S.holm(t["gp_vs_blr_p"].to_numpy())
    return t


def h3(stage: str) -> tuple[pd.DataFrame, dict]:
    m = pd.read_csv(RESULTS / "metrics" / f"{stage}_main.csv")
    keep = m[m["model"].isin(["gp", "gp+cp", "gp+aci", "garch", "blr", "hetgp", "naive", "ar"])]
    t = keep[["task", "model", "n", "cov50", "cov90", "cov95", "kupiec90_p", "indep90_p", "ks_p", "berkowitz_p"]].copy()
    t["abs_err90"] = (t["cov90"] - 0.90).abs()
    aci = t[t["model"] == "gp+aci"]
    gp = t[t["model"] == "gp"]
    summ = {"tasks": int(len(aci)), "aci_within_2.5pp": int((aci["abs_err90"] <= 0.025).sum()),
            "aci_share_within": float((aci["abs_err90"] <= 0.025).mean()),
            "H3a_supported": bool((aci["abs_err90"] <= 0.025).mean() >= 0.8),
            "kupiec_rejections_gp": int((gp["kupiec90_p"] < 0.05).sum()),
            "kupiec_rejections_aci": int((aci["kupiec90_p"] < 0.05).sum()),
            "H3b_supported": bool((aci["kupiec90_p"] < 0.05).sum() < (gp["kupiec90_p"] < 0.05).sum()),
            "independence_rejections": {mm: int((t[t.model == mm]["indep90_p"] < 0.05).sum()) for mm in t["model"].unique()}}
    return t, summ


def h4() -> dict:
    if not has_runs(("hist", "test"), "EQ-chg-h21"):
        return {"skipped": SKIPPED}
    fc = pd.concat([load_runs(s)["EQ-chg-h21"] for s in ("hist", "test")], ignore_index=True)
    ds = load_series("EQ", end=REGISTERED_DATA_END["EQ"])          # onsets only inside the registered vintage
    allo = ds.dates[weekly_origins(ds.dates, "1927-01-01")]
    st = weekly_market_state(allo)
    holdout = pd.DatetimeIndex(sorted(fc["origin"].unique()))
    us = uncertainty_series(fc)
    measures = {"garch": "garch:sd", "gp": "gp:sd", "gp_epistemic": "gp:eps_sd", "hetgp": "hetgp:sd",
                "blr": "blr:sd", "naive": "naive:sd"}
    out = {}
    for kind in ("vol", "dd"):
        ev = [d for d in onsets(st, kind) if d in set(holdout)]
        rows = []
        for label, key in measures.items():
            r = event_study(us[key].reindex(holdout), ev)
            rows.append({"measure": label, **{k: v for k, v in r.items() if k != "path"}, "path": r.get("path")})
        t = pd.DataFrame(rows)
        t["p_holm"] = S.holm(t["pvalue"].to_numpy())
        sig = {label: us[key].reindex(holdout) for label, key in measures.items()}
        sig["realized_vol (benchmark)"] = np.log(st["vol"].reindex(holdout))
        aucs = early_warning(sig, ev, holdout)
        out[kind] = {"n_events": len(ev), "events": [str(d.date()) for d in ev], "event_study": t.to_dict(orient="records"),
                     "early_warning": aucs.to_dict(orient="records")}
    return out


def h5() -> dict:
    if not has_runs(("hist", "test"), "EQ-chg-h5"):
        return {"skipped": SKIPPED}
    out = {}
    models = ["naive", "rolling", "garch", "blr", "gp", "hetgp"]
    for stage in ("hist", "test"):
        fc = load_runs(stage)["EQ-chg-h5"]
        for cost in (2.0, 10.0):
            tab, bts = run_sizing(fc, models, cost)
            tests = {}
            for name, (a, b, side) in {"H5a": ("vt:garch", "constant", "greater"), "H5b": ("vt:gp", "vt:garch", "two"),
                                        "H5c": ("kelly:gp", "vt:gp", "two")}.items():
                r = S.bootstrap_sharpe_diff(bts[a]["net"].to_numpy(), bts[b]["net"].to_numpy(), 52.0, 5000, 8.0, seed=7)
                r["p"] = r["p_greater"] if side == "greater" else r["pvalue"]
                tests[name] = {"a": a, "b": b, **r}
            ps = [tests[k]["p"] for k in ("H5a", "H5b", "H5c")]
            for k, ph in zip(("H5a", "H5b", "H5c"), S.holm(np.array(ps))):
                tests[k]["p_holm"] = float(ph)
            out[f"{stage}_cost{int(cost)}"] = {"table": tab.to_dict(orient="records"), "tests": tests}
    return out


def options_tests() -> dict:
    if not has_runs(("test",), "SPX-rv-h21") or not has_runs(("test",), "SPX-chg-h21"):
        return {"skipped": SKIPPED}
    rv = task_frame("test", "SPX-rv-h21")
    chg = task_frame("test", "SPX-chg-h21")
    m = pd.read_csv(RESULTS / "metrics" / "test_main.csv")
    rnd = m[(m.task == "SPX-chg-h21") & (m.model == "rnd")].iloc[0].to_dict()
    return {"O1_iv_cal_vs_blr": pair_test(rv, "iv_cal", "blr"),
            "O1_extra_iv_raw_vs_blr": pair_test(rv, "iv_raw", "blr"),
            "O2_rnd_calibration": {k: rnd[k] for k in ("n", "cov50", "cov90", "cov95", "kupiec90_p", "ks_p", "berkowitz_p", "pit_mean", "crps")},
            "O3_rnd_vs_garch": pair_test(chg, "rnd", "garch")}


def panel_tests() -> dict:
    out = {}
    if has_panel("semis"):
        out["P1_guidance_cp_vs_gp"] = panel_pair("semis", "test", "guidance+cp", "gp", guided=True)
        out["P1_extra_guidance_vs_gp"] = panel_pair("semis", "test", "guidance", "gp", guided=True)
        out["P2_semis_gp_vs_blr"] = panel_pair("semis", "test", "gp", "blr")
    out["P2_roa_gp_vs_blr"] = panel_pair("roa", "test", "gp", "blr") if has_panel("roa") else SKIPPED
    return out


def fmt(x, nd=3):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "-"
    return f"{x:.{nd}f}" if isinstance(x, float) else str(x)


def main() -> None:
    res = {"generated": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
           "preregistration_commit": "6852f407e2f3b0915c5837a9079cd664d754d0ba"}
    t1 = h1("test")
    t1h = h1("hist")
    t3, s3 = h3("test")
    res["H1_test"] = t1.to_dict(orient="records")
    res["H1_hist"] = t1h.to_dict(orient="records")
    res["H3"] = {"summary": s3, "table": t3.to_dict(orient="records")}
    res["H4"] = h4()
    res["H5"] = h5()
    res["O"] = options_tests()
    res["P"] = panel_tests()
    out = RESULTS / "hypotheses"
    out.mkdir(parents=True, exist_ok=True)
    from mwf.export import _clean           # NaN -> null: strict JSON that browsers can parse
    (out / "holdout_results.json").write_text(json.dumps(_clean(res), indent=1, allow_nan=False), encoding="utf-8")
    t1.to_csv(out / "H1_test.csv", index=False, float_format="%.6g")
    t1h.to_csv(out / "H1_hist.csv", index=False, float_format="%.6g")
    t3.to_csv(out / "H3_test.csv", index=False, float_format="%.6g")
    print("H1 test:\n", t1[["task", "b", "crps_a", "crps_b", "skill", "p_a_better", "p_holm", "win", "gp_vs_blr_skill", "gp_vs_blr_p_holm"]].round(4).to_string(index=False))
    print("\nH1 hist:\n", t1h[["task", "b", "skill", "p_a_better", "p_holm", "win", "gp_vs_blr_skill", "gp_vs_blr_p_holm"]].round(4).to_string(index=False))
    print("\nH3:", json.dumps(s3, indent=1))
    for kind in ("vol", "dd"):
        if kind not in res["H4"]:
            print("\nH4:", res["H4"].get("skipped"))
            break
        print(f"\nH4 {kind}: n={res['H4'][kind]['n_events']}")
        print(pd.DataFrame(res["H4"][kind]["event_study"]).drop(columns=["path"]).round(4).to_string(index=False))
        print(pd.DataFrame(res["H4"][kind]["early_warning"]).round(3).to_string(index=False))
    for k, v in res["H5"].items():
        if not isinstance(v, dict):
            print("\nH5:", v)
            continue
        print(f"\nH5 {k}")
        print(pd.DataFrame(v["table"])[["rule", "sharpe", "ann_vol", "max_dd", "avg_w", "turnover_pa"]].round(3).to_string(index=False))
        print({t: (round(x["diff"], 3), round(x["p"], 3), round(x["p_holm"], 3)) for t, x in v["tests"].items()})
    print("\nO:", json.dumps(res["O"], indent=1, default=float))
    print("\nP:", json.dumps(res["P"], indent=1, default=float))


if __name__ == "__main__":
    main()
