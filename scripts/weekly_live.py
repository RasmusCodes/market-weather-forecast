r"""Weekend run of the live forecast ledger (Windows task "mwf live weekly": Saturday and Sunday 10:00, New York).

    .venv\Scripts\python.exe scripts\weekly_live.py             # what the task runs (through pythonw.exe)
    .venv\Scripts\python.exe scripts\weekly_live.py --dry-run   # checks only: no forecasts, commit or push

1. Checks the checkout: branch main, no uncommitted change to a tracked file, a GitHub noreply identity and nothing
   local that origin lacks (this job's own unpushed commits from an earlier run are pushed first); then it
   fast-forwards to origin/main.
2. Runs `mwf live`: downloads the open series again, forecasts the latest complete week, scores matured rows. A
   series whose download fails stays on its last table; the log, the status file and the commit message name it.
3. Checks the result before committing: rows on record unchanged apart from empty score columns now filled, no
   duplicate ids, every hash verifies, the download copy equals the ledger, live.json and the downloads manifest are
   strict JSON and agree with it, and no other tracked file changed. If anything fails, the four live files go back
   to HEAD (the failed copies stay in logs/) so the next run starts clean.
4. Commits the four live files and pushes them. The push time on GitHub is the public record that a row existed
   before its outcome did.
5. If the website checkout sits next to this repository (..\website\tools\publish_app.py), it makes the site's copies
   of the three live files equal to HEAD's (apps/market-weather/data/ only). It refuses when any other file in those
   folders differs between HEAD and the site, because those changes wait for a reviewed publish.

The ledger holds one row per task, model and origin, so a second run in a week adds nothing. The Sunday run retries a
Saturday that had no new data or no network. Weekend runs matter: Treasury rows are strictly live only when they are
written between the week's last data (Friday's, or Thursday's on Good Friday) and the next business day.
Logs: logs/weekly_live_<date>.log. Last result: logs/weekly_live_status.json.
Exit codes: 0 done or nothing new; 1 `mwf live` failed; 2 a check refused before anything was pushed;
3 a push failed, or the site update was refused or failed.
"""
from __future__ import annotations

import argparse
import datetime as dt
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "logs"
LEDGER = "results/live/forecasts.csv"
WEB_LIVE = ["web/data/live.json", "web/data/downloads/live_forecasts.csv", "web/data/downloads/manifest.json"]
LIVE_FILES = [LEDGER, *WEB_LIVE]
MANIFEST = ROOT / "data" / "processed" / "manifest.json"
LIVE_TABLES = ("rates", "commodities")                   # the tables `mwf live` downloads again
SUBJECT = "Live ledger: run of "                         # every commit of this job starts so
SITE = ROOT.parent / "website"
PUBLISHER = SITE / "tools" / "publish_app.py"
SLUG = "market-weather"
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)   # under pythonw (Task Scheduler) no console windows pop up
ENV = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
       "GIT_TERMINAL_PROMPT": "0", "GCM_INTERACTIVE": "never"}   # same BLAS as the ledger's rows; never wait on a prompt
LOG_PATH = LOGS / "weekly_live.log"


class Stop(Exception):
    def __init__(self, code: int, msg: str):
        super().__init__(msg)
        self.code = code


def log(*parts) -> None:
    line = f"{dt.datetime.now():%H:%M:%S} " + " ".join(str(p) for p in parts)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(line + "\n")
    if sys.stdout is not None:
        print(line, flush=True)


def run(cmd: list[str], timeout: int = 300, cwd: Path = ROOT) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=cwd, env=ENV, capture_output=True, text=True, encoding="utf-8", errors="replace",
                          timeout=timeout, creationflags=NO_WINDOW)


def git(*args: str, code: int = 2, timeout: int = 300) -> str:
    r = run(["git", *args], timeout)
    if r.returncode:
        raise Stop(code, f"git {' '.join(args)} failed: {(r.stderr or r.stdout).strip()[:500]}")
    return r.stdout.strip()


def head_bytes(path: str) -> bytes | None:
    r = subprocess.run(["git", "show", f"HEAD:{path}"], cwd=ROOT, env=ENV, capture_output=True, creationflags=NO_WINDOW)
    return r.stdout if r.returncode == 0 else None


def lines(text: str) -> list[str]:
    return [x for x in text.splitlines() if x.strip()]


def strict_json(text: str):
    def reject(c):
        raise ValueError(f"non-standard JSON constant {c}")
    return json.loads(text, parse_constant=reject)


# ---------------------------------------------------------------------------------------------------- git
def own_commit(sha: str) -> bool:
    """A commit this job made: its subject, and only the live files."""
    files = set(lines(git("diff-tree", "--no-commit-id", "--name-only", "-r", sha)))
    return git("log", "-1", "--format=%s", sha).startswith(SUBJECT) and files <= set(LIVE_FILES)


def push() -> None:
    if run(["git", "push", "--quiet", "origin", "main"]).returncode == 0:
        return
    git("fetch", "--quiet", "origin", "main", code=3)
    base = git("merge-base", "HEAD", "origin/main", code=3)
    if lines(git("diff", "--name-only", base, "origin/main", "--", *LIVE_FILES, code=3)):
        raise Stop(3, "push rejected, and origin/main changed the live files meanwhile: left for a person")
    if run(["git", "rebase", "--quiet", "origin/main"]).returncode:
        run(["git", "rebase", "--abort"])
        raise Stop(3, "push rejected and the rebase onto origin/main failed (aborted): left for a person")
    git("push", "--quiet", "origin", "main", code=3)
    log("pushed after rebasing onto origin/main")


def preflight(dry: bool) -> None:
    branch = git("rev-parse", "--abbrev-ref", "HEAD")
    if branch != "main":
        raise Stop(2, f"the checkout is on {branch!r}, not main")
    dirty = git("status", "--porcelain", "--untracked-files=no")
    if dirty:
        raise Stop(2, "uncommitted changes to tracked files (someone at work here?):\n" + dirty)
    if not git("config", "user.email").endswith("@users.noreply.github.com"):
        raise Stop(2, "git user.email is not a GitHub noreply address")
    git("fetch", "--quiet", "origin", "main", code=3)
    ahead = lines(git("rev-list", "--reverse", "origin/main..HEAD"))
    if ahead:
        if not all(own_commit(c) for c in ahead):
            raise Stop(2, f"local main has {len(ahead)} commit(s) that origin lacks, not all from this job: not pushing")
        log(f"{len(ahead)} earlier run commit(s) never reached origin:", "would push" if dry else "pushing")
        if not dry:
            push()
    behind = int(git("rev-list", "--count", "HEAD..origin/main"))
    if behind:
        log(f"origin/main is {behind} commit(s) ahead:", "would fast-forward" if dry else "fast-forwarding")
        if not dry:
            git("merge", "--ff-only", "--quiet", "origin/main")
    log("checkout ok at", git("rev-parse", "--short", "HEAD"))


def restore(keep_as: str | None) -> None:
    """Put the live files back to HEAD; with keep_as, keep the discarded copies in logs/<keep_as>/."""
    changed = set(lines(git("diff", "--name-only", "HEAD")))
    mine = [f for f in LIVE_FILES if f in changed]
    if not mine:
        return
    if keep_as:
        dest = LOGS / keep_as
        dest.mkdir(parents=True, exist_ok=True)
        for f in mine:
            shutil.copy2(ROOT / f, dest / f.replace("/", "__"))
        log(f"kept the discarded files in logs/{keep_as}/")
    git("checkout", "HEAD", "--", *mine)


# ---------------------------------------------------------------------------------------------------- the run
def live_run() -> None:
    py = str(Path(sys.executable).with_name("python.exe"))      # console python: its children share its hidden console
    log("running mwf live")
    t0 = time.time()
    with LOG_PATH.open("a", encoding="utf-8") as f:
        r = subprocess.run([py, "-X", "utf8", "-u", "-m", "mwf.cli", "live"], cwd=ROOT, env=ENV, stdout=f,
                           stderr=subprocess.STDOUT, timeout=3600, creationflags=NO_WINDOW)
    if r.returncode:
        raise Stop(1, f"mwf live exited with {r.returncode}")
    log(f"mwf live done in {time.time() - t0:.0f} s")


def stale_tables(started: dt.datetime) -> dict[str, str]:
    """Live tables this run did not rebuild: their download failed and `mwf live` kept the table built before."""
    try:
        tables = json.loads(MANIFEST.read_text(encoding="utf-8"))["tables"]
    except (OSError, ValueError, KeyError):
        return {t: "no data manifest" for t in LIVE_TABLES}
    out = {}
    for t in LIVE_TABLES:
        e = tables.get(t, {})
        built = dt.datetime.fromisoformat(e["built_at"]) if e.get("built_at") else None
        if built is None or built < started.replace(microsecond=0):
            out[t] = f"data through {e.get('end')}, table built {e.get('built_at')}"
    return out


def check_outputs(old: bytes | None) -> dict:
    """Is the new ledger the old one plus new rows and newly filled scores, and do the web files agree with it?"""
    import pandas as pd

    from mwf.live import SCORE_COLS, load_ledger, verify

    unexpected = sorted(set(lines(git("diff", "--name-only", "HEAD"))) - set(LIVE_FILES))
    if unexpected:
        raise Stop(2, f"mwf live changed tracked files outside the live set: {unexpected}")
    new = (ROOT / LEDGER).read_bytes()
    if old is not None and new == old:
        return {"changed": False}
    n = pd.read_csv(io.BytesIO(new), dtype=str, keep_default_na=False)
    if n["experiment_id"].duplicated().any():
        raise Stop(2, "duplicate experiment ids in the ledger")
    o = pd.read_csv(io.BytesIO(old), dtype=str, keep_default_na=False) if old else n.iloc[:0]
    if list(o.columns) != list(n.columns):
        raise Stop(2, "the ledger's columns changed")
    if not o["experiment_id"].isin(n["experiment_id"]).all():
        raise Stop(2, "rows on record disappeared from the ledger")
    now_old = n.set_index("experiment_id").loc[o["experiment_id"]].reset_index()[list(o.columns)]
    o = o.reset_index(drop=True)
    moved = [c for c in o.columns if c not in SCORE_COLS and not (o[c].to_numpy() == now_old[c].to_numpy()).all()]
    if moved:
        raise Stop(2, f"rows on record changed in {moved}")
    for c in SCORE_COLS:
        was = (o[c] != "").to_numpy()
        if not (o[c].to_numpy()[was] == now_old[c].to_numpy()[was]).all():
            raise Stop(2, f"a score already on record changed ({c})")
    problems = verify(load_ledger())
    if problems:
        raise Stop(2, f"hash check failed: {problems[:5]}")
    if (ROOT / WEB_LIVE[1]).read_bytes() != new:
        raise Stop(2, f"{WEB_LIVE[1]} is not a copy of the ledger")
    live = strict_json((ROOT / WEB_LIVE[0]).read_text(encoding="utf-8"))
    if live["summary"]["rows"] != len(n) or len(live["rows"]) != len(n):
        raise Stop(2, "live.json does not describe the ledger")
    man = strict_json((ROOT / WEB_LIVE[2]).read_text(encoding="utf-8"))
    entry = next((f for f in man["files"] if f["name"] == "live_forecasts.csv"), {})
    if entry.get("bytes") != len(new) or entry.get("rows") != len(n):
        raise Stop(2, "the downloads manifest does not describe the ledger")
    added = n[~n["experiment_id"].isin(o["experiment_id"])]
    return {"changed": True, "rows": len(n), "added": len(added),
            "added_strictly_live": int(added["strictly_live"].str.lower().eq("true").sum()),
            "origins": sorted(set(added["origin"])), "scored": int(((o["y"] == "") & (now_old["y"] != "")).sum()),
            "matured": int((n["y"] != "").sum())}


def commit(info: dict, ny_date: str, stale: dict[str, str] | None = None) -> str:
    git("add", "--", *LIVE_FILES)
    staged = set(lines(git("diff", "--cached", "--name-only")))
    if not staged <= set(LIVE_FILES):
        raise Stop(2, f"files other than the live set are staged: {sorted(staged - set(LIVE_FILES))}")
    subject = f"{SUBJECT}{ny_date} ({info['added']} new forecasts, {info['scored']} scored)"
    body = (f"Written by scripts/weekly_live.py. New rows: {info['added']} ({info['added_strictly_live']} strictly live)"
            + (f", origin {', '.join(info['origins'])}" if info["origins"] else "")
            + f".\nMatured rows: {info['matured']} of {info['rows']}.\n"
            + "".join(f"Not refreshed in this run (download failed): {t}, {s}.\n" for t, s in (stale or {}).items()))
    msg = LOGS / "weekly_live_commit.txt"
    msg.write_text(f"{subject}\n\n{body}", encoding="utf-8")
    git("commit", "--quiet", "-F", str(msg))
    sha = git("rev-parse", "HEAD")
    log("committed", sha[:7], subject)
    return sha


# ---------------------------------------------------------------------------------------------------- website
def publish_site(dry: bool) -> list[str]:
    """Make the site's copies of the live files equal to HEAD's; every other file of those folders must already be."""
    if not PUBLISHER.exists():
        log("no website checkout next to this repository: the site is not updated")
        return []
    app = SITE / "apps" / SLUG
    site_py = SITE / ".venv" / "Scripts" / "python.exe"
    py = str(site_py if site_py.exists() else Path(sys.executable).with_name("python.exe"))
    pushed = []
    with tempfile.TemporaryDirectory(dir=LOGS) as tmp:
        for sub in ("data", "data/downloads"):
            names = []
            for row in lines(git("ls-tree", "HEAD", f"web/{sub}/", code=3)):
                meta, path = row.split("\t", 1)
                if meta.split()[1] == "blob":
                    names.append(path.rsplit("/", 1)[1])
            on_site = sorted(p.name for p in (app / sub).iterdir() if p.is_file()) if (app / sub).is_dir() else []
            if sorted(names) != on_site:
                raise Stop(3, f"web/{sub}/ and the site's apps/{SLUG}/{sub}/ hold different files: publish by hand")
            stage = Path(tmp) / sub.replace("/", "_")
            stage.mkdir()
            for name in names:
                rel, data = f"web/{sub}/{name}", head_bytes(f"web/{sub}/{name}")
                if data is None:
                    raise Stop(3, f"cannot read {rel} at HEAD")
                if rel not in WEB_LIVE and data != (app / sub / name).read_bytes():
                    raise Stop(3, f"{rel} differs between HEAD and the site; this job publishes only the live files")
                (stage / name).write_bytes(data)
            args = [py, "-X", "utf8", "-u", str(PUBLISHER), SLUG, str(stage), "--subdir", sub,
                    "--message", f"{SLUG}: live forecast ledger ({sub}/)"] + (["--dry-run"] if dry else [])
            r = run(args, timeout=900, cwd=SITE)
            for x in lines(r.stdout + r.stderr):
                log("  site:", x)
            if r.returncode:
                raise Stop(3, f"publish_app.py ({sub}/) exited with {r.returncode}")
            pushed += re.findall(r"pushed ([0-9a-f]{40})", r.stdout)
    return pushed


def dry_checks() -> None:
    from mwf.live import load_ledger, verify

    problems = verify(load_ledger())
    if problems:
        raise Stop(2, f"hash check failed: {problems[:5]}")
    log("ledger hashes verify")
    r = run(["git", "push", "--dry-run", "--porcelain", "origin", "main"])
    if r.returncode:
        raise Stop(3, f"git push --dry-run failed: {(r.stderr or r.stdout).strip()[:300]}")
    log("git can push to origin")
    if run(["gh", "auth", "status"], timeout=120).returncode:
        raise Stop(3, "the gh CLI is not logged in")
    log("gh is logged in")


# ---------------------------------------------------------------------------------------------------- main
def main() -> int:
    global LOG_PATH
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dry-run", action="store_true", help="checks only: no forecasts, no commit, no push")
    ap.add_argument("--no-site", action="store_true", help="do not touch the website")
    a = ap.parse_args()
    LOGS.mkdir(exist_ok=True)
    started = dt.datetime.now(dt.timezone.utc)
    LOG_PATH = LOGS / f"weekly_live_{dt.datetime.now():%Y%m%d_%H%M%S}.log"
    import pandas as pd
    ny_date = str(pd.Timestamp(started).tz_convert("America/New_York").date())
    status = {"started": started.isoformat(timespec="seconds"), "dry_run": a.dry_run, "log": LOG_PATH.name}
    lock = LOGS / "weekly_live.lock"
    code = 0
    try:
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            if time.time() - lock.stat().st_mtime < 2 * 3600:
                raise Stop(2, "another run holds logs/weekly_live.lock (less than 2 hours old)") from None
            log("taking over a stale lock")
            fd = os.open(lock, os.O_WRONLY | os.O_TRUNC)
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
        try:
            log(f"weekly live run ({'dry run' if a.dry_run else 'real'}), New York date {ny_date}")
            preflight(a.dry_run)
            if a.dry_run:
                dry_checks()
            else:
                old = head_bytes(LEDGER)
                try:
                    live_run()
                    info = check_outputs(old)
                except BaseException:
                    restore(keep_as=f"failed_{dt.datetime.now():%Y%m%d_%H%M%S}")
                    raise
                status.update(info)
                stale = stale_tables(started)
                if stale:
                    status["stale"] = stale
                    for t, s in stale.items():
                        log(f"WARNING {t} not refreshed (its download failed): {s}")
                if info["changed"]:
                    status["commit"] = commit(info, ny_date, stale)
                    push()
                    status["pushed"] = True
                    log("pushed to origin")
                else:
                    restore(keep_as=None)          # only generation stamps changed: nothing worth a commit
                    log("the ledger did not change: nothing to commit")
            if not a.no_site:
                status["site_commits"] = publish_site(a.dry_run)
            status["result"] = "dry run passed" if a.dry_run else (
                "ok" + (f" (stale: {', '.join(status['stale'])})" if status.get("stale") else ""))
        finally:
            lock.unlink(missing_ok=True)
    except Stop as e:
        code, status["result"] = e.code, f"stopped (exit {e.code}): {e}"
        log("STOPPED:", e)
    except Exception:
        code, status["result"] = 1, "crashed: " + traceback.format_exc(limit=3).strip().splitlines()[-1]
        log("CRASHED:\n" + traceback.format_exc())
    status["finished"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    status["exit"] = code
    (LOGS / "weekly_live_status.json").write_text(json.dumps(status, indent=1), encoding="utf-8")
    log("exit", code)
    return code


if __name__ == "__main__":
    sys.exit(main())
