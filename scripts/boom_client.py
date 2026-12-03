"""
Minimal client for the BOOM alert-broker API (the archive behind Babamul).

Credentials are never stored in the repo: env vars BOOM_USERNAME / BOOM_PASSWORD,
or a login file (BOOM_LOGIN_FILE, default ~/Documents/Projects/BOOM/login.txt)
with `username: ...` and `password: ...` lines.
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Any, Callable

import requests

log = logging.getLogger("boom")

BOOM_URL = "https://api.kaboom.caltech.edu"
DEFAULT_LOGIN_FILE = "~/Documents/Projects/BOOM/login.txt"
ALERT_CATALOG = {"ztf": "ZTF_alerts", "lsst": "LSST_alerts"}
AUX_CATALOG = {"ztf": "ZTF_alerts_aux", "lsst": "LSST_alerts_aux"}


class NoCredentials(RuntimeError):
    pass


def credentials() -> tuple[str, str]:
    """Return (username, password) from env vars or the out-of-tree login file."""
    user, pw = os.environ.get("BOOM_USERNAME"), os.environ.get("BOOM_PASSWORD")
    if user and pw:
        return user, pw
    path = Path(os.environ.get("BOOM_LOGIN_FILE", DEFAULT_LOGIN_FILE)).expanduser()
    if not path.exists():
        raise NoCredentials(
            f"BOOM credentials not found (set BOOM_USERNAME/BOOM_PASSWORD or provide {path})")
    fields = {}
    for line in path.read_text().splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            fields[k.strip()] = v.strip()
    if not (fields.get("username") and fields.get("password")):
        raise NoCredentials(f"{path} lacks 'username:' / 'password:' lines")
    return fields["username"], fields["password"]


def _retry(fn: Callable[[], Any], what: str, tries: int = 4) -> Any:
    """Call fn with exponential backoff. Only the exception type/status is logged, never request contents."""
    for i in range(tries):
        try:
            return fn()
        except Exception as err:  # noqa: BLE001
            if i == tries - 1:
                raise
            wait = 2 ** i
            log.warning("%s failed (%s); retrying in %ds", what, type(err).__name__, wait)
            time.sleep(wait)


class Boom:
    def __init__(self, timeout: float = 120.0) -> None:
        user, pw = credentials()
        self.timeout = timeout
        self.session = requests.Session()

        def auth() -> requests.Response:
            r = self.session.post(f"{BOOM_URL}/auth", data={"username": user, "password": pw},
                                  timeout=timeout)
            r.raise_for_status()
            return r

        r = _retry(auth, "BOOM auth")
        self.session.headers["Authorization"] = f"Bearer {r.json()['access_token']}"

    def _post(self, path: str, body: dict[str, Any]) -> Any:
        def call() -> Any:
            r = self.session.post(f"{BOOM_URL}{path}",
                                  json={k: v for k, v in body.items() if v is not None},
                                  timeout=self.timeout)
            if not r.ok:
                raise RuntimeError(f"POST {path} -> HTTP {r.status_code}")
            return r.json()["data"]
        return _retry(call, f"BOOM {path}")

    def find(self, catalog: str, filter: dict[str, Any], projection: dict[str, Any] | None = None,
             sort: dict[str, int] | None = None, limit: int | None = None) -> list[dict[str, Any]]:
        return self._post("/queries/find", {"catalog_name": catalog, "filter": filter,
                                            "projection": projection, "sort": sort, "limit": limit,
                                            "max_time_ms": 60_000})

    def cone(self, catalog: str, ra: float, dec: float, radius_arcsec: float,
             projection: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        data = self._post("/queries/cone_search", {
            "catalog_name": catalog, "object_coordinates": {"target": [ra, dec]},
            "radius": radius_arcsec, "unit": "Arcseconds", "filter": {}, "projection": projection})
        return data["target"]

    def objects(self, survey: str, ra: float, dec: float, radius_arcsec: float) -> list[dict[str, Any]]:
        """Aux documents (one per alerting object) in the cone: prv_candidates, fp_hists, coordinates."""
        return self.cone(AUX_CATALOG[survey], ra, dec, radius_arcsec)

    def alert_candidates(self, survey: str, object_id: str) -> list[dict[str, Any]]:
        """`candidate` of every alert of an object (the newest is not yet in aux prv_candidates)."""
        oid: Any = object_id if survey == "ztf" else int(object_id)
        docs = self.find(ALERT_CATALOG[survey], {"objectId": oid}, {"candidate": 1},
                         sort={"candidate.jd": 1})
        if not docs and survey == "lsst":
            docs = self.find(ALERT_CATALOG[survey], {"objectId": str(object_id)}, {"candidate": 1})
        return [d["candidate"] for d in docs if "candidate" in d]
