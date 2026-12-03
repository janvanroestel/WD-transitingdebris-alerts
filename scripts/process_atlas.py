"""
ATLAS forced difference photometry -> total-flux light curves for the website.

ATLAS difference fluxes are relative to a template that contains the star, so the
total flux is  F = F_diff + F_ref(band)  with F_ref the star's quiescent flux in the
ATLAS c / o band. F_ref is predicted from the star's SED (Pan-STARRS1 DR2 grizy, or
other archival photometry when PS1 does not cover the position) averaged over the
ATLAS band, and cached with its provenance in data/atlas_ref/{name}.json.

Usage:

    python scripts/process_atlas.py --incremental    # daily (CI): only new, observable epochs, then process
    python scripts/process_atlas.py --fetch          # queue/poll full-history ATLAS jobs, then process
    python scripts/process_atlas.py                  # process cached raw files only
    python scripts/process_atlas.py --names WD1145+017 --refresh-ref

The incremental update requests, per target, only the epochs after its last successful query (minus a
short overlap), and only if the target was observable from an ATLAS unit since then (night at the site
and above airmass 2), so targets behind the Sun are not queried. Targets without a raw file get one
full-history request. The last query per target is kept in atlas_raw/query_state.json.

Credentials: env var ATLASFORCED_SECRET_KEY only (never stored). Raw server files are committed in
atlas_raw/ (the incremental update needs the history).

Outputs data/atlas/{name}.json: nightly-binned total flux per band (flux in uJy and in
the site's flux unit, mag null for non-positive flux) plus the reference provenance.
"""

from __future__ import annotations

import argparse
import glob
import io
import json
import logging
import os
import re
import time

import numpy as np
import pandas as pd
import requests

from common import BASE_DIR, load_objects, load_overrides, record_status

log = logging.getLogger("process_atlas")

ATLAS_URL = "https://fallingstar-data.com/forcedphot"
MJD_MIN = 57000.0
POLL_S = 30.0
RAW_DIR = os.path.join(BASE_DIR, "data", "atlas_raw")   # committed: incremental updates need the history
REF_DIR = os.path.join(BASE_DIR, "data", "atlas_ref")
OUT_DIR = os.path.join(BASE_DIR, "data", "atlas")
ASTROMETRY_PATH = os.path.join(REF_DIR, "astrometry.json")
STATE_PATH = os.path.join(RAW_DIR, "query_state.json")   # last successful query (MJD) per target

# Incremental update / observability
OVERLAP_DAYS = 2.0         # re-request this much before the last query (late reductions)
MIN_REQUERY_DAYS = 0.5     # no new request within this time of the last successful one
# ATLAS units: (latitude, east longitude) in deg
ATLAS_SITES: dict[str, tuple[float, float]] = {
    "HKO (Haleakala)": (20.7075, -156.2571),
    "MLO (Mauna Loa)": (19.5363, -155.5765),
    "CHL (El Sauce)": (-30.4710, -70.7650),
    "STH (Sutherland)": (-32.3800, 20.8100),
    "TDO (Teide)": (28.3000, -16.5100),
}
SUN_ALT_MAX = -12.0        # deg: the site is in (nautical-astronomical) night
TARGET_ALT_MIN = 30.0      # deg: airmass <= 2
OBS_STEP_DAYS = 15.0 / 1440.0

# Quality cuts (as in the paper analysis)
MAX_CHIN = 3.0
# PS1 match radius: 1.5" so that a neighbour at ~3" is never taken as the target
PS1_RADIUS_ARCSEC = 1.5
MIN_MAG5SIG = 17.5
MAX_MAJ_PX = 3.5
# ATLAS top-hat band edges (Tonry+18), Angstrom
ATLAS_TOPHAT = {"c": (4200.0, 6500.0), "o": (5600.0, 8200.0)}
PS1_BANDS = {"g": 4810.0, "r": 6170.0, "i": 7520.0, "z": 8660.0, "y": 9620.0}
SED_LAM_RANGE = (3500.0, 10000.0)
REF_REL_FLOOR = 0.03  # systematic floor on the SED-predicted reference flux
# Reference calibration against ZTF forced photometry: ATLAS band -> (ZTF filter, PS1 band of the colour term)
FP_DIR = os.path.join(BASE_DIR, "data", "forcedphot")
ZTF_PARTNER = {"o": ("ZTF_r", "r"), "c": ("ZTF_g", "g")}
MIN_CAL_NIGHTS = 10
# Site flux unit is 10^(-0.4 * AB mag); 1 uJy is AB 23.9
UJY_TO_SITE_FLUX = 10 ** (-0.4 * 23.9)
# Fallback photometry tables (dossier output) for positions outside PS1
DOSSIER_GLOBS = ["/home/jan/Documents/Projects/WD_debris/paper2/followup/**/star_{gaia}/photometry.csv",
                 "/home/jan/Documents/Projects/WD_debris/paper2/followup/{gaia}/**/photometry.csv"]
FALLBACK_SURVEYS = [("PS1",), ("LS DR10", "DES", "DELVE", "DECaPS", "SMASH"), ("SDSS",), ("Gaia",)]


# --------------------------------------------------------------------------- astrometry
def gaia_astrometry(objects: pd.DataFrame, refresh: bool = False) -> dict[str, dict]:
    """Gaia DR3 position/PM (epoch 2016.0) of each target; cached. A gaia_id in the overrides wins
    over the positional match (nearest source, ties broken by G magnitude)."""
    cache: dict[str, dict] = {}
    if os.path.exists(ASTROMETRY_PATH) and not refresh:
        with open(ASTROMETRY_PATH) as f:
            cache = json.load(f)
    overrides = load_overrides()
    def stale(name: str) -> bool:
        fixed = overrides.get(name, {}).get("gaia_id")
        return name not in cache or (fixed is not None and cache[name].get("gaia_id") != fixed)

    todo = [r for _, r in objects.iterrows() if stale(r["name"])]
    if todo:
        from astroquery.gaia import Gaia
        for r in todo:
            fixed = overrides.get(r["name"], {}).get("gaia_id")
            if fixed is not None:
                q = (f"SELECT source_id, ra, dec, pmra, pmdec, phot_g_mean_mag "
                     f"FROM gaiadr3.gaia_source WHERE source_id = {int(fixed)}")
            else:
                q = (f"SELECT TOP 10 source_id, ra, dec, pmra, pmdec, phot_g_mean_mag, "
                     f"DISTANCE(POINT('ICRS',ra,dec), POINT('ICRS',{r['ra_deg']},{r['dec_deg']})) AS d "
                     f"FROM gaiadr3.gaia_source WHERE 1=CONTAINS(POINT('ICRS',ra,dec), "
                     f"CIRCLE('ICRS',{r['ra_deg']},{r['dec_deg']},{8 / 3600.0})) ORDER BY d")
            tab = Gaia.launch_job(q).get_results().to_pandas()
            tab.columns = [c.lower() for c in tab.columns]
            if tab.empty:
                log.warning("%s: no Gaia source within 8 arcsec; using catalogue position, PM=0", r["name"])
                cache[r["name"]] = dict(ra=r["ra_deg"], dec=r["dec_deg"], pmra=0.0, pmdec=0.0, gaia_id=None)
                continue
            # closest in G magnitude to the catalogue magnitude, ties/missing mags -> closest on sky
            # pick the row first, then read it column-wise: a row Series would be float64 and round the 19-digit source_id
            if fixed is not None:
                idx = tab.index[0]
            else:
                tab["dm"] = (tab["phot_g_mean_mag"] - float(r["mag"])).abs().fillna(99.0)
                tab["score"] = tab["dm"] + 0.3 * tab["d"] * 3600.0
                idx = tab["score"].idxmin()
            row = {c: tab.at[idx, c] for c in ("source_id", "ra", "dec", "pmra", "pmdec")}
            dm = 0.0 if fixed is not None else float(tab.at[idx, "dm"])
            log.info("%s -> Gaia DR3 %d%s", r["name"], row["source_id"], "" if fixed is not None else f" (dm={dm:.2f})")
            cache[r["name"]] = dict(ra=float(row["ra"]), dec=float(row["dec"]),
                                    pmra=float(np.nan_to_num(row["pmra"])), pmdec=float(np.nan_to_num(row["pmdec"])),
                                    gaia_id=int(row["source_id"]))
        os.makedirs(REF_DIR, exist_ok=True)
        with open(ASTROMETRY_PATH, "w") as f:
            json.dump(cache, f, indent=1)
    return cache


# --------------------------------------------------------------------------- ATLAS server
def _headers() -> dict[str, str]:
    tok = os.environ.get("ATLASFORCED_SECRET_KEY")
    if not tok:
        raise RuntimeError("ATLASFORCED_SECRET_KEY is not set")
    return {"Authorization": f"Token {tok}", "Accept": "application/json"}


def _throttle_wait(text: str) -> float:
    for pattern, scale in ((r"available in (\d+) seconds", 1), (r"available in (\d+) minutes", 60)):
        m = re.search(pattern, text)
        if m:
            return float(m.group(1)) * scale + 1
    return 10.0


def submit(astro: dict, mjd_min: float = MJD_MIN, deadline: float | None = None) -> str | None:
    """Queue a difference-photometry job at the Gaia position + PM; returns the task URL, or None if the
    time budget (deadline, time.time()) would be exceeded. mjd_min limits the returned epochs."""
    data = {"ra": astro["ra"], "dec": astro["dec"], "radec_epoch_year": 2016.0,
            "propermotion_ra": astro["pmra"], "propermotion_dec": astro["pmdec"],
            "mjd_min": mjd_min, "use_reduced": False, "send_email": False}
    for _ in range(60):
        if deadline is not None and time.time() > deadline:
            return None
        r = requests.post(f"{ATLAS_URL}/queue/", headers=_headers(), data=data, timeout=60)
        if r.status_code == 201:
            return str(r.json()["url"])
        if r.status_code == 429:
            wait = _throttle_wait(r.text)
            if deadline is not None and time.time() + wait > deadline:
                return None
            log.info("ATLAS throttled; waiting %.0f s", wait)
            time.sleep(min(wait, 600))
            continue
        raise RuntimeError(f"ATLAS queue failed: HTTP {r.status_code}")
    raise RuntimeError("ATLAS queue: still throttled after 60 attempts")


def poll(task_url: str, timeout_s: float = 3600.0) -> str | None:
    """Wait for a task and return the result text (None on timeout); deletes the server task afterwards."""
    h, t0 = _headers(), time.time()
    while time.time() - t0 < timeout_s:
        try:
            r = requests.get(task_url, headers=h, timeout=60)
            r.raise_for_status()
            task = r.json()
        except requests.RequestException as err:
            log.warning("ATLAS poll: %s", type(err).__name__)
            task = {}
        if task.get("finishtimestamp"):
            if not task.get("result_url"):
                log.error("ATLAS task finished without result: %s", task.get("error_msg"))
                return None
            res = requests.get(task["result_url"], headers=h, timeout=120)
            # keep the task (and any cached file) unless the result is a valid ATLAS table
            if not res.ok or not res.text.lstrip().startswith("###MJD"):
                log.error("ATLAS result invalid (HTTP %s); task kept, cache unchanged", res.status_code)
                return None
            try:
                requests.delete(task_url, headers=h, timeout=60)
            except requests.RequestException:
                pass
            return res.text
        time.sleep(POLL_S)
    log.error("ATLAS task %s timed out", task_url)
    return None


def fetch_all(names: list[str], astrometry: dict[str, dict], use_cache: bool) -> None:
    """Queue every job first (they run in parallel server-side), then collect them."""
    os.makedirs(RAW_DIR, exist_ok=True)
    jobs = []
    for name in names:
        path = os.path.join(RAW_DIR, f"{name}_diff.txt")
        if use_cache and os.path.exists(path):
            continue
        jobs.append((name, path, submit(astrometry[name])))
        log.info("queued %s", name)
    for name, path, url in jobs:
        text = poll(url)
        if text is None:
            log.error("%s: no ATLAS result; keeping any cached file", name)
            continue
        with open(path, "w") as f:
            f.write(text)
        log.info("wrote raw ATLAS for %s (%d lines)", name, text.count("\n"))


def parse_raw_text(text: str) -> pd.DataFrame:
    """ATLAS forced-photometry table ("###MJD ..." header, whitespace separated)."""
    df = pd.read_csv(io.StringIO(text.replace("###", "")), sep=r"\s+")
    return df.rename(columns={df.columns[0]: "MJD"})


def read_raw(path: str) -> pd.DataFrame:
    with open(path) as f:
        return parse_raw_text(f.read())


def write_raw(path: str, df: pd.DataFrame) -> None:
    """Write a raw table atomically: explicit NaN token, round-trip check, then replace the old file."""
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write("###" + " ".join(df.columns) + "\n")
        df.to_csv(f, sep=" ", header=False, index=False, na_rep="nan")
    check = read_raw(tmp)
    ok = list(check.columns) == list(df.columns) and len(check) == len(df)
    if ok:
        num = df.select_dtypes("number").columns
        ok = np.allclose(check[num].to_numpy(float), df[num].to_numpy(float), rtol=1e-6, atol=1e-6, equal_nan=True)
    if not ok:
        os.remove(tmp)
        raise RuntimeError(f"raw file round trip failed for {path}; original kept")
    os.replace(tmp, path)


def merge_raw(path: str, new_text: str) -> int:
    """Merge a server result into the stored raw file (epochs keyed by the Obs id). Returns epochs added."""
    new = parse_raw_text(new_text)
    old = read_raw(path) if os.path.exists(path) else new.iloc[0:0]
    merged = pd.concat([old, new], ignore_index=True)
    key = "Obs" if "Obs" in merged else ["MJD", "F", "uJy"]
    merged = merged.drop_duplicates(subset=key, keep="last").sort_values("MJD").reset_index(drop=True)
    if os.path.exists(path) and len(merged) == len(old):
        return 0  # nothing new: keep the stored file byte-identical (no daily reformatting diffs)
    write_raw(path, merged)
    return len(merged) - len(old)


def _check_task(task_url: str) -> tuple[bool, str | None]:
    """One status check: (finished, result text or None). The server task is deleted only after a valid result."""
    h = _headers()
    try:
        r = requests.get(task_url, headers=h, timeout=60)
        r.raise_for_status()
        task = r.json()
    except requests.RequestException as err:
        log.warning("ATLAS status check failed: %s", type(err).__name__)
        return False, None
    if not task.get("finishtimestamp"):
        return False, None
    if not task.get("result_url"):
        return True, None
    res = requests.get(task["result_url"], headers=h, timeout=120)
    if not res.ok or not res.text.lstrip().startswith("###MJD"):
        log.error("ATLAS result invalid (HTTP %s); task kept", res.status_code)
        return True, None
    try:
        requests.delete(task_url, headers=h, timeout=60)
    except requests.RequestException:
        pass
    return True, res.text


PENDING_PATH = os.path.join(RAW_DIR, "pending_tasks.json")


def mjd_now() -> float:
    return time.time() / 86400.0 + 40587.0


def _altitude(lat_deg: float, lst_rad: np.ndarray, ra_rad: np.ndarray | float,
              dec_rad: np.ndarray | float) -> np.ndarray:
    """Altitude [deg] for latitude, local sidereal time and RA/Dec (all vectorised)."""
    lat = np.deg2rad(lat_deg)
    sin_alt = np.sin(lat) * np.sin(dec_rad) + np.cos(lat) * np.cos(dec_rad) * np.cos(lst_rad - ra_rad)
    return np.rad2deg(np.arcsin(np.clip(sin_alt, -1.0, 1.0)))


def observable_hours(ra_deg: float, dec_deg: float, mjd0: float, mjd1: float) -> float:
    """Hours in [mjd0, mjd1] (15-min grid, at most the last 400 d) during which the target is above
    TARGET_ALT_MIN while the Sun is below SUN_ALT_MAX at one or more ATLAS units."""
    from astropy.coordinates import get_sun
    from astropy.time import Time

    mjd0 = max(mjd0, mjd1 - 400.0)
    if mjd1 <= mjd0:
        return 0.0
    t = np.arange(mjd0, mjd1, OBS_STEP_DAYS)
    sun = get_sun(Time(t, format="mjd"))
    sun_ra, sun_dec = sun.ra.rad, sun.dec.rad
    gmst = np.deg2rad((280.46061837 + 360.98564736629 * (t - 51544.5)) % 360.0)
    ra, dec = np.deg2rad(ra_deg), np.deg2rad(dec_deg)
    ok = np.zeros(t.size, dtype=bool)
    for lat, lon in ATLAS_SITES.values():
        lst = gmst + np.deg2rad(lon)
        ok |= (_altitude(lat, lst, sun_ra, sun_dec) < SUN_ALT_MAX) & (_altitude(lat, lst, ra, dec) > TARGET_ALT_MIN)
    return float(ok.sum() * OBS_STEP_DAYS * 24.0)


def load_state() -> dict[str, dict]:
    if not os.path.exists(STATE_PATH):
        return {}
    with open(STATE_PATH) as f:
        return json.load(f)


def save_state(state: dict[str, dict]) -> None:
    tmp = STATE_PATH + ".tmp"
    with open(tmp, "w") as f:
        json.dump(dict(sorted(state.items())), f, indent=1)
        f.write("\n")
    os.replace(tmp, STATE_PATH)


def collect(jobs: list[dict], deadline: float, state: dict[str, dict]) -> list[dict]:
    """Poll the jobs in rounds until all finish or the deadline passes; merge each finished result and record
    its submission time as the target's last successful query. Returns the jobs still unfinished."""
    remaining = list(jobs)
    while remaining and time.time() < deadline:
        still = []
        for j in remaining:
            done, text = _check_task(j["url"])
            if not done:
                still.append(j)
            elif text is None:
                log.warning("%s: no valid result", j["name"])
            else:
                log.info("%s: %d new epochs merged", j["name"], merge_raw(j["path"], text))
                if j.get("submitted_mjd") is not None:
                    state[j["name"]] = {"last_query_mjd": round(float(j["submitted_mjd"]), 5)}
        remaining = still
        if remaining:
            time.sleep(max(0.0, min(POLL_S, deadline - time.time())))
    return remaining


def load_pending() -> list[dict]:
    if not os.path.exists(PENDING_PATH):
        return []
    with open(PENDING_PATH) as f:
        return json.load(f)


def save_pending(jobs: list[dict]) -> None:
    tmp = PENDING_PATH + ".tmp"
    with open(tmp, "w") as f:
        json.dump([{k: j.get(k) for k in ("name", "path", "url", "submitted_mjd")} for j in jobs], f, indent=1)
    os.replace(tmp, PENDING_PATH)


def plan_request(name: str, astro: dict, state: dict[str, dict], now: float) -> tuple[float | None, str]:
    """(mjd_min of the request or None to skip it, reason). A target without a raw file gets the full history;
    otherwise the window starts at the later of its last epoch and its last successful query, minus
    OVERLAP_DAYS, and is requested only if the target was observable by ATLAS in that window."""
    path = os.path.join(RAW_DIR, f"{name}_diff.txt")
    if not os.path.exists(path):
        return MJD_MIN, "new target: full history"
    last_epoch = float(read_raw(path)["MJD"].max())
    last_query = state.get(name, {}).get("last_query_mjd")
    if last_query is not None and now - last_query < MIN_REQUERY_DAYS:
        return None, f"queried {24 * (now - last_query):.1f} h ago"
    since = max(last_epoch, last_query if last_query is not None else -np.inf)
    hours = observable_hours(astro["ra"], astro["dec"], since, now)
    if hours <= 0.0:
        return None, f"not observable by ATLAS since MJD {since:.1f} (Sun)"
    return since - OVERLAP_DAYS, f"{hours:.1f} h observable since MJD {since:.1f}"


def update_incremental(names: list[str], astrometry: dict[str, dict], max_minutes: float) -> None:
    """Daily update. Jobs left unfinished by an earlier run are collected first; then each target gets at most
    one request (plan_request): only new epochs, only when it was observable. Nothing is submitted once the
    budget is nearly spent, and unfinished jobs are saved for the next run."""
    deadline = time.time() + max_minutes * 60.0
    os.makedirs(RAW_DIR, exist_ok=True)
    state = load_state()
    jobs = [j for j in load_pending() if os.path.exists(j["path"]) or j["name"] in names]
    pending_names = {j["name"] for j in jobs}
    n_skip = 0
    for name in names:
        if name in pending_names:
            continue
        now = mjd_now()
        mjd_min, why = plan_request(name, astrometry[name], state, now)
        if mjd_min is None:
            log.info("%-16s skipped: %s", name, why)
            n_skip += 1
            continue
        if time.time() > deadline - 120:
            log.warning("%s: no time left to submit; kept as is", name)
            continue
        url = submit(astrometry[name], mjd_min=mjd_min, deadline=deadline)
        if url is None:
            log.warning("%s: submission skipped (time budget)", name)
            continue
        jobs.append({"name": name, "path": os.path.join(RAW_DIR, f"{name}_diff.txt"), "url": url,
                     "submitted_mjd": now})
        log.info("%-16s queued from MJD %.1f (%s)", name, mjd_min, why)
    log.info("ATLAS: %d job(s) to collect, %d target(s) skipped", len(jobs), n_skip)
    remaining = collect(jobs, deadline, state)
    save_state(state)
    save_pending(remaining)
    if remaining:
        log.warning("%d job(s) not finished; saved for the next run", len(remaining))


# --------------------------------------------------------------------------- reference flux
def ab_to_ujy(mag: np.ndarray | float) -> np.ndarray | float:
    return 10 ** (-0.4 * (np.asarray(mag, dtype=float) - 23.9))


def fetch_ps1(astro: dict) -> list[tuple[float, float, float, str]]:
    """PS1 DR2 mean PSF photometry (lam_eff, flux_uJy, err_uJy, band) of the target, [] if not covered."""
    # PS1 mean positions are at ~epoch 2012.5: move the Gaia (2016.0) position back by 3.5 yr
    dt = -3.5
    ra = astro["ra"] + astro["pmra"] / 3.6e6 * dt / max(np.cos(np.radians(astro["dec"])), 1e-3)
    dec = astro["dec"] + astro["pmdec"] / 3.6e6 * dt
    cols = "objID,raMean,decMean,nDetections," + ",".join(f"{b}MeanPSFMag,{b}MeanPSFMagErr" for b in PS1_BANDS)
    url = ("https://catalogs.mast.stsci.edu/api/v0.1/panstarrs/dr2/mean.csv"
           f"?ra={ra}&dec={dec}&radius={PS1_RADIUS_ARCSEC / 3600.0}&columns=[{cols}]")
    r = requests.get(url, timeout=90)
    if not r.ok or not r.text.strip() or "objID" not in r.text:
        return []
    df = pd.read_csv(io.StringIO(r.text))
    if df.empty:
        return []
    df["sep"] = np.hypot((df.raMean - ra) * np.cos(np.radians(dec)), df.decMean - dec) * 3600.0
    df = df[df["sep"] <= PS1_RADIUS_ARCSEC]
    if df.empty:
        return []
    row = df.sort_values("sep").iloc[0]
    pts = []
    for b, lam in PS1_BANDS.items():
        m, e = row[f"{b}MeanPSFMag"], row[f"{b}MeanPSFMagErr"]
        if np.isfinite(m) and m > 0 and np.isfinite(e) and e > 0:
            f = float(ab_to_ujy(m))
            pts.append((lam, f, 0.921 * f * e, b))
    return pts


def dossier_photometry(gaia_id: int | None) -> tuple[str, list[tuple[float, float, float, str]]]:
    """Archival photometry from a local star-dossier photometry.csv (first reference survey group with >=2 bands)."""
    if gaia_id is None:
        return "", []
    files = [p for g in DOSSIER_GLOBS for p in glob.glob(g.format(gaia=gaia_id), recursive=True)]
    if not files:
        return "", []
    df = pd.read_csv(files[0])
    df = df[(df["status"] == "detection") & df["lam_eff"].between(*SED_LAM_RANGE) & (df["flux_uJy"] > 0)]
    for group in FALLBACK_SURVEYS:
        sel = df[df["survey"].isin(group)]
        if sel["band"].nunique() >= 2:
            pts = [(float(r.lam_eff), float(r.flux_uJy), float(r.flux_err_uJy), str(r.band))
                   for r in sel.itertuples()]
            return "/".join(sorted(sel["survey"].unique())), pts
    return "", []


def band_flux(points: list[tuple[float, float, float, str]], band: str) -> tuple[float, float]:
    """Mean F_nu over the ATLAS top-hat band from a piecewise-linear (in wavelength) SED through the points."""
    pts = sorted(points)
    lam = np.array([p[0] for p in pts])
    flux = np.array([p[1] for p in pts])
    err = np.array([p[2] for p in pts])
    lo, hi = ATLAS_TOPHAT[band]
    grid = np.linspace(lo, hi, 200)
    ref = float(np.mean(np.interp(grid, lam, flux)))
    inside = (lam >= lo - 300) & (lam <= hi + 300)
    stat = float(np.sqrt(np.sum(err[inside] ** 2)) / max(inside.sum(), 1)) if inside.any() else 0.0
    return ref, float(np.hypot(stat, REF_REL_FLOOR * ref))


def get_reference(name: str, astro: dict, refresh: bool) -> dict:
    """Reference c/o flux of a target with provenance; cached in data/atlas_ref/{name}.json."""
    path = os.path.join(REF_DIR, f"{name}.json")
    if os.path.exists(path) and not refresh:
        with open(path) as f:
            return json.load(f)
    source, pts = "", []
    if astro["dec"] > -30.0:
        pts = fetch_ps1(astro)
        source = "PS1 DR2"
        if len(pts) < 2:
            pts = []
    if not pts:
        source, pts = dossier_photometry(astro.get("gaia_id"))
    ref: dict = {"name": name, "gaia_id": astro.get("gaia_id"), "ref_ok": False, "source": source or None}
    if len(pts) >= 2:
        ref["ref_ok"] = True
        ref["sed_points"] = [{"lam": p[0], "flux_uJy": round(p[1], 3), "err_uJy": round(p[2], 3), "band": p[3]}
                             for p in pts]
        ref["bands"] = {b: dict(zip(("flux_uJy", "err_uJy"), (round(v, 3) for v in band_flux(pts, b))))
                        for b in ATLAS_TOPHAT}
    else:
        log.warning("%s: no usable reference photometry; ATLAS not plotted", name)
    os.makedirs(REF_DIR, exist_ok=True)
    with open(path, "w") as f:
        json.dump(ref, f, indent=1)
    return ref


# --------------------------------------------------------------------------- processing
def ztf_nightly(name: str) -> dict[str, pd.Series]:
    """Nightly median ZTF forced-photometry total flux [uJy] per filter, indexed by observing night
    (floor(MJD - 2/3), the 16:00 UT boundary of bin_nightly)."""
    path = os.path.join(FP_DIR, f"{name}.json")
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        d = json.load(f)
    if not d.get("jd"):
        return {}
    z = pd.DataFrame({"night": np.floor(np.array(d["jd"]) - 2400000.5 - 2.0 / 3.0),
                      "flux": np.array(d["flux"], float) / UJY_TO_SITE_FLUX, "filter": d["filter"]})
    return {f: g.groupby("night")["flux"].median() for f, g in z.groupby("filter")}


def calibrate_reference(name: str, binned: pd.DataFrame, ref: dict, bands: list[str]) -> dict[str, dict]:
    """Reference flux per band from simultaneous ZTF forced photometry. The SED (PS1) reference assumes the star
    had its PS1-epoch brightness in the ATLAS template, which fails for strongly variable stars and then scales
    every dip wrongly. Instead, on nights with both, the ATLAS total flux must equal the ZTF flux times the
    quiescent colour ratio (ATLAS band / PS1 band from the SED): F_ref = median(k * F_ZTF - F_diff).
    Bands with fewer than MIN_CAL_NIGHTS shared nights keep the SED reference."""
    ztf = ztf_nightly(name)
    sed = {p["band"]: p["flux_uJy"] for p in ref.get("sed_points", [])}
    out = {}
    for b in bands:
        zf, ps1 = ZTF_PARTNER[b]
        sed_ref = ref["bands"][b]["flux_uJy"]
        entry = {"flux_uJy": sed_ref, "err_uJy": ref["bands"][b]["err_uJy"], "method": "SED", "n_nights": 0}
        if zf in ztf and sed.get(ps1, 0) > 0:
            k = sed_ref / sed[ps1]
            a = binned[binned["band"] == b]
            night = np.floor(a["mjd"].to_numpy() - 2.0 / 3.0)
            zt = ztf[zf].reindex(night).to_numpy()
            ok = np.isfinite(zt)
            if ok.sum() >= MIN_CAL_NIGHTS:
                off = k * zt[ok] - a["diff_uJy"].to_numpy()[ok]
                med = float(np.median(off))
                err = float(1.4826 * np.median(np.abs(off - med)) / np.sqrt(ok.sum()))
                if med > 0:
                    entry = {"flux_uJy": round(med, 3), "err_uJy": round(float(np.hypot(err, 0.01 * med)), 3),
                             "method": f"ZTF {zf[-1]} (colour {k:.3f})", "n_nights": int(ok.sum()),
                             "sed_flux_uJy": sed_ref}
        out[b] = entry
        log.info("%-16s ATLAS %s reference %.1f uJy (%s, %d nights; SED %.1f)", name, b, entry["flux_uJy"],
                 entry["method"], entry["n_nights"], sed_ref)
    return out


MAX_ERR_FACTOR = 50.0  # drop epochs whose error or |flux| is far beyond the file's typical error (bad subtractions)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    med_err = float(df["duJy"].median())
    good = ((df["err"] == 0) & (df["chi/N"] < MAX_CHIN) & (df["duJy"] > 0) & (df["mag5sig"] > MIN_MAG5SIG)
            & (df["maj"] < MAX_MAJ_PX) & np.isfinite(df["uJy"])
            & (df["duJy"] < MAX_ERR_FACTOR * med_err / 5.0) & (np.abs(df["uJy"]) < MAX_ERR_FACTOR * med_err))
    return df[good]


def bin_nightly(df: pd.DataFrame) -> pd.DataFrame:
    """Weighted nightly mean per band in flux space, with 3-sigma clipping inside a night (n >= 3)."""
    rows = []
    # observing night with the 16:00 UT boundary used on the website (daytime in Hawaii)
    df = df.assign(night=np.floor(df["MJD"] - 2.0 / 3.0).astype(int))
    for (band, night), g in df.groupby(["F", "night"]):
        f, e, t = g["flux"].to_numpy(), g["duJy"].to_numpy(), g["MJD"].to_numpy()
        if len(f) >= 3:
            keep = np.abs(f - np.median(f)) < 3.0 * np.maximum(e, 1.4826 * np.median(np.abs(f - np.median(f))))
            if keep.sum() >= 2:
                f, e, t = f[keep], e[keep], t[keep]
        w = 1.0 / e ** 2
        mean = float(np.sum(w * f) / np.sum(w))
        formal = float(1.0 / np.sqrt(np.sum(w)))
        sem = float(np.std(f, ddof=1) / np.sqrt(len(f))) if len(f) > 1 else 0.0
        rows.append((band, float(np.mean(t)), mean, max(formal, sem), len(f)))
    return pd.DataFrame(rows, columns=["band", "mjd", "flux_uJy", "flux_unc_uJy", "n"]).sort_values("mjd")


def process_target(name: str, ref: dict, override: dict) -> dict | None:
    raw_path = os.path.join(RAW_DIR, f"{name}_diff.txt")
    if not os.path.exists(raw_path):
        log.warning("%s: no raw ATLAS file", name)
        return None
    result: dict = {"name": name, "ref_ok": ref["ref_ok"], "reference": {
        "source": ref.get("source"), "gaia_id": ref.get("gaia_id"), "bands": ref.get("bands")}}
    empty = {"jd": [], "flux": [], "flux_unc": [], "flux_uJy": [], "mag": [], "mag_unc": [],
             "filter": [], "n_exp": []}
    if not ref["ref_ok"]:
        return {**result, **empty}
    bands = override.get("atlas_bands", ["c", "o"])
    df = clean(read_raw(raw_path))
    df = df[df["F"].isin(bands)].copy()
    # bin the difference fluxes, then add the reference flux (calibrated against ZTF where possible)
    df["flux"] = df["uJy"]
    binned = bin_nightly(df).rename(columns={"flux_uJy": "diff_uJy"})
    cal = calibrate_reference(name, binned, ref, bands)
    result["reference"]["calibration"] = cal
    binned["flux_uJy"] = binned["diff_uJy"] + binned["band"].map({b: cal[b]["flux_uJy"] for b in bands})
    # total-flux error = binned difference error combined with the reference error (shared calibration)
    ref_err = binned["band"].map({b: cal[b]["err_uJy"] for b in bands}).to_numpy(float)
    flux = binned["flux_uJy"].to_numpy()
    unc = np.hypot(binned["flux_unc_uJy"].to_numpy(), ref_err)
    pos = flux > 0
    mag = np.where(pos, 23.9 - 2.5 * np.log10(np.where(pos, flux, 1.0)), np.nan)
    mag_unc = np.where(pos, 1.0857 * unc / np.where(pos, flux, 1.0), np.nan)

    def clean_list(a: np.ndarray, nd: int) -> list:
        return [None if not np.isfinite(x) else round(float(x), nd) for x in a]

    return {**result,
            "jd": [round(m + 2400000.5, 5) for m in binned["mjd"]],
            "flux_uJy": clean_list(flux, 3),
            "flux": [float(x) * UJY_TO_SITE_FLUX for x in flux],
            "flux_unc": [float(x) * UJY_TO_SITE_FLUX for x in unc],
            "mag": clean_list(mag, 4), "mag_unc": clean_list(mag_unc, 4),
            "filter": [f"ATLAS_{b}" for b in binned["band"]],
            "n_exp": binned["n"].astype(int).tolist()}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--fetch", action="store_true", help="query the ATLAS server for fresh raw files")
    ap.add_argument("--use-cache", action="store_true", help="with --fetch: skip targets with a raw file")
    ap.add_argument("--refresh-ref", action="store_true", help="recompute reference fluxes")
    ap.add_argument("--refresh-astrometry", action="store_true")
    ap.add_argument("--incremental", action="store_true",
                    help="daily update: query only new, observable epochs (new targets: full history), then process")
    ap.add_argument("--max-minutes", type=float, default=45.0, help="time budget of the incremental update")
    ap.add_argument("--names", nargs="+", help="restrict to these object names")
    args = ap.parse_args()

    objects = load_objects()
    if args.names:
        objects = objects[objects["name"].isin(args.names)]
    overrides = load_overrides()
    astrometry = gaia_astrometry(objects, args.refresh_astrometry)
    names = objects["name"].tolist()
    if args.fetch:
        fetch_all(names, astrometry, args.use_cache)
    if args.incremental:
        update_incremental(names, astrometry, args.max_minutes)

    os.makedirs(OUT_DIR, exist_ok=True)
    for name in names:
        ref = get_reference(name, astrometry[name], args.refresh_ref)
        res = process_target(name, ref, overrides.get(name, {}))
        if res is None:
            continue
        out_path = os.path.join(OUT_DIR, f"{name}.json")
        with open(out_path + ".tmp", "w") as f:
            json.dump(res, f)
        os.replace(out_path + ".tmp", out_path)
        cnt = pd.Series(res["filter"]).value_counts().to_dict()
        log.info("%-16s ref_ok=%s src=%s bins=%s", name, res["ref_ok"], ref.get("source"), cnt)

    if args.fetch or args.incremental:
        raw = [os.path.join(RAW_DIR, f"{n}_diff.txt") for n in names]
        newest = [float(read_raw(p)["MJD"].max()) for p in raw if os.path.exists(p)]
        record_status("atlas", max(newest, default=None))


if __name__ == "__main__":
    main()
