"""Shared helpers: object lists, per-target overrides and the data update status."""

from __future__ import annotations

import datetime
import json
import os

import astropy.units as u
import pandas as pd
from astropy.coordinates import SkyCoord

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OBJECTS_CSVS = [
    os.path.join(BASE_DIR, "objects_new.csv"),
    os.path.join(BASE_DIR, "objects_known.csv"),
    os.path.join(BASE_DIR, "objects_candidates.csv"),
]
OVERRIDES_PATH = os.path.join(BASE_DIR, "data", "target_overrides.json")
STATUS_PATH = os.path.join(BASE_DIR, "data", "update_status.json")


def load_status() -> dict:
    if not os.path.exists(STATUS_PATH):
        return {}
    with open(STATUS_PATH) as f:
        return json.load(f)


def record_status(source: str, newest_mjd: float | None, queried: bool = True) -> None:
    """Record a successful update of a data source in data/update_status.json (shown on the site).
    queried=True stamps the current UTC time as its last successful query; False (sources that are only
    reprocessed, e.g. the manual ZTF forced photometry) keeps only the newest epoch."""
    status = load_status()
    entry = dict(status.get(source, {}))
    entry["newest_epoch_mjd"] = None if newest_mjd is None else round(float(newest_mjd), 5)
    if queried:
        entry["last_success_utc"] = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    status[source] = entry
    tmp = STATUS_PATH + ".tmp"
    with open(tmp, "w") as f:
        json.dump(dict(sorted(status.items())), f, indent=1)
        f.write("\n")
    os.replace(tmp, STATUS_PATH)


def load_objects(csv_paths=None) -> pd.DataFrame:
    """Load object CSVs (headerless: name, ztf_id, RA, Dec, mag) with decimal-degree coordinates."""
    dfs = []
    for csv_path in csv_paths or OBJECTS_CSVS:
        if not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0:
            continue
        df = pd.read_csv(csv_path, header=None, comment="%",
                         names=["name", "ztf_id", "ra_sex", "dec_sex", "mag"],
                         usecols=[0, 1, 2, 3, 4])
        dfs.append(df.dropna(subset=["name"]))
    if not dfs:
        raise RuntimeError("No object CSV files found")
    df = pd.concat(dfs, ignore_index=True)
    coords = SkyCoord(df["ra_sex"], df["dec_sex"], unit=(u.hourangle, u.deg))
    df["ra_deg"] = coords.ra.deg
    df["dec_deg"] = coords.dec.deg
    return df


def load_overrides() -> dict:
    """Per-target processing overrides, keyed by object name (see data/target_overrides.json)."""
    if not os.path.exists(OVERRIDES_PATH):
        return {}
    with open(OVERRIDES_PATH) as f:
        return {k: v for k, v in json.load(f).items() if not k.startswith("_")}
